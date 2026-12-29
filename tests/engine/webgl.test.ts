/** Drawing without WebGPU: the stand-in for its device (src/engine/gl), on a context that only writes down what it is told. */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import { createGl, fromByte, repack, toHalf } from '../../src/engine/gl/device.ts';
import { openTranslator } from '../../src/engine/gl/naga.ts';
import { openFiles, parseGltf } from '../../src/engine/files.ts';
import { opacity, packCode, packerOf } from '../../src/engine/gl/pack.ts';
import { TABLE_WIDTH, patchGl } from '../../src/engine/gl/patch.ts';
import { FULLSCREEN, T, U, Unsupported, bind, createGpu, layout, screenPass } from '../../src/engine/gpu.ts';
import { farCards } from '../../src/engine/models.ts';
import { patch } from '../../src/engine/surface.ts';
import { BC, MOBILE } from '../../src/engine/textures.ts';
import { OBJECTS } from '../../src/engine/wgsl/objects.ts';
import { ALL_EXTENSIONS, type Bench, assets, bench, canServe, fakeGl, serve } from './webgl.ts';

describe('numbers on their way back', () => {
  it('fit into half floats', () => { for (const [v, h] of [[0, 0], [1, 0x3c00], [-2, 0xc000], [65504, 0x7bff], [1e9, 0x7bff], [0.5, 0x3800], [6.103515625e-5, 0x0400], [5.960464477539063e-8, 1], [1e-12, 0]]) expect(toHalf(v), String(v)).toBe(h); });
  it('look like the format they came from', () => {
    const px = new Float32Array([1, 0.5, 2, 1, 0, 0.25, 4, 1]), a = new ArrayBuffer(256), b = new ArrayBuffer(256); repack(px, 2, 1, 256, 'rg11b10ufloat', a); repack(px, 2, 1, 256, 'rgba16float', b);
    const f = (bits: number, m: number) => { const e = bits >> m, x = (bits & ((1 << m) - 1)) / (1 << m); return e ? 2 ** (e - 15) * (1 + x) : x * 2 ** -14; }, u = new Uint32Array(a), h = new Uint16Array(b);
    expect([0, 1].flatMap(i => [f(u[i] & 2047, 6), f((u[i] >> 11) & 2047, 6), f(u[i] >>> 22, 5)])).toEqual([1, 0.5, 2, 0, 0.25, 4]); expect([...h.subarray(0, 8)].map(x => f(x, 10))).toEqual([...px]);
  });
});

describe('tables', () => {
  it('get every number into its place, wherever a piece begins and ends', () => {
    const f = fakeGl(), g = createGl({ getContext: () => f.gl, addEventListener() { /* never lost */ } } as unknown as HTMLCanvasElement, m => { throw new Error(m); })!, n = 4 * TABLE_WIDTH, b = g.device.createBuffer({ size: n * 16, usage: U.storage | U.copyDst }), have = new Float32Array(n * 4), want = new Float32Array(n * 4); f.loud = true;
    for (const [at, items, skip] of [[0, n, 0], [5, 3, 0], [TABLE_WIDTH - 4, 9, 2], [TABLE_WIDTH, 2 * TABLE_WIDTH, 0], [1000, 2100, 7], [n - 1, 1, 1]]) {
      const px = Float32Array.from({ length: (items + skip) * 4 }, (_, i) => at * 10 + i + 1); f.log.length = 0; g.queue.writeBuffer(b, at * 16, px, skip * 4, items * 4); want.set(px.subarray(skip * 4), at * 4);
      for (const [k, a] of f.log) if (k === 'texSubImage2D') { const [, , x, y, w, h, , , data, from] = a as [number, number, number, number, number, number, number, number, Float32Array, number]; expect(x + w).toBeLessThanOrEqual(TABLE_WIDTH); for (let r = 0; r < h; r++) have.set(data.subarray(from + r * w * 4, from + (r + 1) * w * 4), ((y + r) * TABLE_WIDTH + x) * 4); } expect(have).toEqual(want);
    }
  });
});

describe.skipIf(!canServe)('pipelines with the same shaders', () => {
  it('share one program, and each draw still gets the number of its own first instance', async () => {
    const f = fakeGl(), errors: string[] = [], g = createGl({ getContext: () => f.gl, addEventListener() { /* never lost */ } } as unknown as HTMLCanvasElement, m => errors.push(m))!, D = g.device;
    await g.gl!.open(new Uint8Array(readFileSync(join(assets, 'gl/naga.wasm'))).buffer);
    const module = D.createShaderModule({ code: `@vertex fn vs(@builtin(instance_index) i: u32) -> @builtin(position) vec4f { return vec4f(f32(i)); }
      @vertex fn still() -> @builtin(position) vec4f { return vec4f(0.0); } @fragment fn fs() -> @location(0) vec4f { return vec4f(1.0); }` });
    const make = (cullMode: GPUCullMode, entryPoint: string) => D.createRenderPipeline({ layout: 'auto', vertex: { module, entryPoint }, fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] }, primitive: { topology: 'triangle-list', cullMode } });
    const one = make('back', 'vs'), two = make('none', 'vs'), other = make('back', 'still'), view = D.createTexture({ size: [4, 4], format: 'rgba8unorm', usage: 16 }).createView(); await g.gl!.settled();
    const turns: [GPURenderPipeline, number][] = [[one, 0], [two, 1], [one, 2], [other, 0], [two, 1], [one, 2], [one, 2], [two, 2], [two, 0], [one, 0], [two, 5], [other, 0], [one, 4], [two, 5]]; f.reset(); f.loud = true;
    for (let picture = 0; picture < 2; picture++) { const p = D.createCommandEncoder().beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store' }] }); for (const [pipe, first] of turns) { p.setPipeline(pipe); p.draw(3, 1, 0, first); } p.end(); }
    expect(f.drawn).toEqual([...turns, ...turns].map(t => t[1])); expect(errors).toEqual([]); expect(new Set(f.log.filter(([k]) => k === 'useProgram').map(([, a]) => a[0])).size).toBe(2); expect(() => make('back', 'nobody')).toThrow(/^WebGL: /);
  });
  it('never find two of their uniform buffers in one slot, however many programs there are', async () => {
    const f = fakeGl(), g = createGl({ getContext: () => f.gl, addEventListener() { /* never lost */ } } as unknown as HTMLCanvasElement, m => { throw new Error(m); })!, D = g.device, uniform = () => D.createBuffer({ size: 16, usage: U.uniform | U.copyDst }), frame = layout(g, 'frame', ['uniform']), shared = uniform(), all = bind(g, frame, [shared]);
    await g.gl!.open(new Uint8Array(readFileSync(join(assets, 'gl/naga.wasm'))).buffer); const many = Array.from({ length: 60 }, (_, i) => {
      const own = layout(g, `own ${i}`, ['uniform']), b = uniform(), module = D.createShaderModule({ code: `@group(0) @binding(0) var<uniform> frame: vec4f; @group(1) @binding(0) var<uniform> own: vec4f; @vertex fn vs() -> @builtin(position) vec4f { return frame; } @fragment fn fs() -> @location(0) vec4f { return own * ${i}.5 + frame; }` });
      return { b, group: bind(g, own, [b]), pipe: D.createRenderPipeline({ layout: D.createPipelineLayout({ bindGroupLayouts: [frame, own] }), vertex: { module, entryPoint: 'vs' }, fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] }, primitive: { topology: 'triangle-list' } }) };
    }); await g.gl!.settled(); f.loud = true; const held = (b: GPUBuffer) => (b as unknown as { gl: unknown }).gl, at = new Map<unknown, unknown>(), view = D.createTexture({ size: [4, 4], format: 'rgba8unorm', usage: 16 }).createView();
    for (let picture = 0; picture < 2; picture++) { const p = D.createCommandEncoder().beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store' }] }); p.setBindGroup(0, all); for (const { b, group, pipe } of many) {
      f.log.length = 0; p.setPipeline(pipe); p.setBindGroup(1, group); p.draw(3); const o = (pipe as unknown as { own: { gl: { slots: Map<string, number> } } }).own.gl; for (const [k, a] of f.log) if (k === 'bindBufferBase') at.set(a[1], a[2]); expect(new Set([...o.slots.values()].map(s => at.get(s)))).toEqual(new Set([held(shared), held(b)]));
    } p.end(); }
  });
});

describe('brightness squeezed into bytes', () => {
  it('comes back as it was, from shade to ten times white', () => { for (const v of [0, 0.02, 0.18, 1, 3, 10]) { const e = Math.round(Math.sqrt(v / (1 + v)) * 255); expect(Math.abs(fromByte(e) - v)).toBeLessThan(0.004 + v * (v > 2 ? 0.09 : 0.03)); } expect(fromByte(255)).toBeLessThan(80); });
});

describe.skipIf(!canServe)('the translator', async () => {
  const naga = canServe ? await openTranslator(readFileSync(join(assets, 'gl/naga.wasm'))) : null!;
  it('takes the shaders of models, also when the way of their place of a picture ago carries something else', () => {
    let c = patch(OBJECTS); const all = (code: string) => { const s = naga.read(code); for (const kind of ['inst', 'dyn', 'skin']) for (const e of [`vs_${kind}`, `vs_${kind}_s`]) naga.stage(s, true, e); for (const e of ['fs', 'fs_s']) naga.stage(s, false, e); naga.forget(s); }, one = patchGl(c); all(one); expect(one).toContain('prev: u32'); expect(one).toContain('own(i.prev);');
    for (const at of ['placed(i, id, frame.sunE.w), 1.0)', 'row3(o.p0, o.p1, o.p2, vec4f(lq, 1.0)), 1.0)', 'pq, 1.0)']) { const n = c.replace(`frame.prevViewProj * vec4f(${at}`, 'vec4f(p, 4.0)'); expect(n).not.toBe(c); c = n; }
    const two = patchGl(c); all(two); expect(two).toContain('prev: vec4f'); expect(two).toContain('own(i.stuff);'); expect(two.match(/, which\);/g)!.length).toBe(two.match(/return VO\(/g)!.length);
  });
  it('says what has to be bound, and to what', () => {
    const s = naga.read(`struct U { k: vec4f } @group(1) @binding(0) var<uniform> u: U; @group(0) @binding(2) var s: sampler; @group(2) @binding(3) var t: texture_2d<f32>; @group(2) @binding(4) var h: texture_2d<f32>; override N = 2;
      @fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f { return u.k * textureSampleLevel(t, s, p.xy, 0.0) + textureLoad(h, vec2i(p.xy), 0) * f32(N); } @vertex fn vs(@builtin(instance_index) i: u32) -> @builtin(position) vec4f { return vec4f(f32(i)); }`);
    const f = naga.stage(s, false, 'fs', { N: 7 }), v = naga.stage(s, true, 'vs'); expect(f.blocks.map(b => [b.group, b.binding])).toEqual([[1, 0]]); expect(f.images.map(i => [i.group, i.binding, i.sg, i.sb])).toEqual([[2, 3, 0, 2], [2, 4, -1, -1]]); expect(f.code).toContain('7'); for (const x of [...f.blocks, ...f.images]) expect(f.code).toContain(x.name); expect([f.first, v.first]).toEqual([false, true]); expect(v.code).toContain('naga_vs_first_instance');
    naga.forget(s); expect(() => naga.stage(s, true, 'vs')).toThrow();
  });
  it('says what is wrong with a shader, and where', () => { expect(() => naga.read('fn a() {}\nfn b() -> f32 { return c; }')).toThrow(/line 2/); expect(() => naga.read('fn a() -> f32 { return 1u; }')).toThrow(); const s = naga.read('@fragment fn fs() {}'); expect(() => naga.stage(s, false, 'nobody')).toThrow(/nobody/); });
  it('tells a browser that does not take it from a file that is another one', async () => {
    const { gl } = createGl({ getContext: () => fakeGl().gl, addEventListener() { /* never lost */ } } as unknown as HTMLCanvasElement, () => { /* no matter */ })!, wasm = new Uint8Array(readFileSync(join(assets, 'gl/naga.wasm')));
    await expect(gl!.open(new TextEncoder().encode('<!doctype html><title>Not found</title>').buffer as ArrayBuffer)).rejects.toThrow(/^gl\/naga\.wasm/); await expect(gl!.open(wasm.slice(0, 5000).buffer)).rejects.toThrow(/^WebGL: the translator/); await gl!.open(wasm.buffer);
  });
  it('names no folder of the machine that has built it', () => { const t = readFileSync(join(assets, 'gl/naga.wasm')).toString('latin1'); expect(t).toContain('cargo/registry/'); expect(t.match(/(\.cargo|[/\\](root|home|Users)[/\\])[\w./\\-]{0,60}/g)).toBeNull(); });
  it('writes loops that a phone can unroll', () => {
    const c = naga.stage(naga.read('@fragment fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f { var s = 0.0; for (var i = 0; i < 5; i++) { if (p.x > f32(i)) { continue; } for (var j = 0u; j < 3u; j += 1u) { s += f32(j); } } return vec4f(s); }'), false, 'fs').code; expect(c).not.toContain('loop_init'); expect(c.match(/while\(true\)/g)!.length).toBe(2); expect(c.match(/i = \(_e\d+ \+ 1\);/g)!.length).toBe(2);          // the step stands before `continue` and at the end
  });
  it('turns the encoders of textures.ts into fragment shaders', () => { for (const [code, names] of [[MOBILE, ['astc', 'eac']], [BC, ['bc7', 'bc5']]] as const) for (const srgb of [false, true]) { const s = naga.read(FULLSCREEN + packCode(code, srgb)); for (const n of names) expect(naga.stage(s, false, n).code).toContain('out uvec4'); } });
});

describe('shaders for WebGL', () => {
  const c = patchGl(patch(OBJECTS));
  it('read tables from textures', () => { expect(c).not.toContain('var<storage'); expect(c).toContain('let o = insts_at(id & 0xfffffu);'); expect(c).toContain('fn insts_at(i: u32) -> Inst'); expect(c).not.toMatch(/\b(insts|dyns|joints)\[/); });
  it('leave out how things move', () => { expect(c).not.toContain('prevViewProj *'); expect(c).not.toContain('let pq ='); });
  it('do not ask a material for numbers that have made room for others', () => { expect(() => patchGl(`${patch(OBJECTS)}\nfn odd() -> f32 { return mat.rock; }`)).toThrow(/mat\.rock/); });
  it('say how many samples are covered, not which', () => { expect(c).not.toContain('sample_mask'); expect(c).toContain('return Shared(vec4f(out.c.rgb, mask));'); expect(() => patchGl(patch(OBJECTS).replace('var mask = 15u;', 'var mask = 7u;'))).toThrow(); });
  it('cut the leaves as if their pictures were not smaller than with WebGPU', () => {
    const line = 'let s = a * (1.0 + mip * keen);', now = 'let s = a * (1.0 + (mip + 1.0) * keen);'; expect(c).toContain(line); const small = patchGl(patch(OBJECTS), 1); expect(small).toContain(now); expect(small.replace(now, line)).toBe(c); expect(patchGl('fn other() {}', 1)).toBe('fn other() {}'); expect(() => patchGl(patch(OBJECTS).replace(line, 'let s = a;'), 1)).toThrow(/cut/);
  });
  it('two levels that change places always cover a pixel together', () => {
    const count = (f: number, n: number) => Math.min(4, Math.max(0, Math.ceil(4 * Math.min(f < 0 ? -2 * f : 2 - 2 * f, 1) - n))); for (let f = 0.01; f < 1; f += 0.01) for (let n = 0; n < 1; n += 0.07) expect(Math.max(count(f, n), count(-f - 0.001, n)), `${f} ${n}`).toBe(4);
  });
});

describe('far trees', () => {
  it.skipIf(!canServe)('are found in the pictures of their leaves', async () => {
    const done = serve(['oak_a', 'wagon']); try { const files = await openFiles('./assets/'), oak = await parseGltf(files, 'models/oak_a.glb'), car = await parseGltf(files, 'models/wagon.glb'), at = farCards(oak, oak.materials.find(m => m.cutout)!)!; expect(at[0]).toBeLessThan(0.01); expect(at[1]).toBeGreaterThan(0.74); expect(at[2]).toBeGreaterThan(0.99); expect(at[3]).toBeLessThan(1); for (const m of [oak.materials.find(m => !m.cutout)!, ...car.materials]) expect(farCards(car, m)).toBeNull(); } finally { done(); }
  });
  it('are as opaque as most of their crown', () => { const w = 16, px = new Uint8Array(w * w * 4); for (let y = 0; y < w; y++) for (let x = 0; x < w; x++) px[(y * w + x) * 4 + 3] = y < 8 ? 255 : x < 9 ? 0 : x < 11 ? 40 + y : 79; expect(opacity(px, w, 0, 8, w, w)).toBe(79); expect(opacity(px, w, 0, 0, w, 8)).toBe(255); expect(opacity(px, w, 0, 8, 9, w)).toBe(0); });
});

describe('the choice of a way to draw', () => {
  const none = () => { /* nothing goes wrong */ }, page = (gl: unknown) => ({ canvas: { getContext: () => gl, addEventListener: none } as unknown as HTMLCanvasElement }), offer = (gpu: unknown) => vi.stubGlobal('navigator', gpu === undefined ? {} : { gpu }); afterAll(() => { vi.unstubAllGlobals(); });
  it('is WebGL where there is no WebGPU, or no card for it, or one that does not open', async () => {
    for (const gpu of [undefined, { requestAdapter: async () => null }, { requestAdapter: async () => ({ features: new Set(), limits: {}, info: {}, requestDevice: async () => { throw new Error('no device'); } }) }]) { offer(gpu); const g = await createGpu(none, undefined, page(fakeGl().gl)); expect(g.gl).toBeDefined(); expect(g.pack).toBeNull(); expect(g.hdr).toBe('rg11b10ufloat'); }
  });
  it('begins with WebGL where WebGPU has failed before, and still tries WebGPU if that does not open, unless somebody wants WebGL and nothing else', async () => {
    const device = { features: new Set(), queue: {}, lost: new Promise(none), addEventListener: none }, asked: string[] = [], canvas = (...can: string[]) => ({ canvas: { getContext: (k: string) => { asked.push(k); return k === 'webgl2' && can.includes(k) ? fakeGl().gl : can.includes(k) ? {} : null; }, addEventListener: none } as unknown as HTMLCanvasElement });
    offer({ requestAdapter: async () => ({ features: new Set(), limits: {}, info: {}, requestDevice: async () => (asked.push('device'), device) }), getPreferredCanvasFormat: () => 'bgra8unorm' });
    const got = async (o: Parameters<typeof createGpu>[2]) => { asked.length = 0; return createGpu(none, undefined, o).then(g => (g.gl ? 'WebGL' : 'WebGPU'), e => `${e instanceof Unsupported} ${e.message}`); };
    expect([await got(canvas('webgl2', 'webgpu')), asked.join()]).toEqual(['WebGPU', 'device']); expect([await got({ ...canvas('webgl2', 'webgpu'), first: true }), asked.join()]).toEqual(['WebGL', 'webgl2']);
    expect([await got({ ...canvas('webgpu'), first: true }), asked.join()]).toEqual(['WebGPU', 'webgl2,device,webgpu']); expect([await got({ ...canvas('webgpu'), force: true }), asked.join()]).toEqual(['true webgl', 'webgl2']);
    // WebGL has opened the canvas but cannot draw what is needed: nobody else can have the canvas then
    expect(await got({ canvas: { getContext: (k: string) => (k === 'webgl2' ? fakeGl([]).gl : null), addEventListener: none } as unknown as HTMLCanvasElement, first: true })).toBe('true canvas');
    offer(undefined); expect([await got({ ...canvas(), first: true }), asked.join()]).toEqual(['true webgpu', 'webgl2']);
  });
  it('does without small bright numbers and without depth from 0 to 1', async () => { offer(undefined); const g = await createGpu(none, undefined, page(fakeGl(ALL_EXTENSIONS.filter(x => x === 'EXT_color_buffer_half_float')).gl)); expect(g.hdr).toBe('rgba16float'); });
  it('says that nothing works where there is neither, or a card that cannot draw what is brighter than white', async () => { offer(undefined); await expect(createGpu(none, undefined, page(null))).rejects.toThrow(Unsupported); await expect(createGpu(none, undefined, page(fakeGl([]).gl))).rejects.toThrow(Unsupported); });
});

const MODELS = ['rider_a', 'rider_anim', 'board', 'wagon', 'van', 'pickup', 'grass', 'oak_a', 'oak_b', 'shrubs', 'rocks', 'props'], ONE_BY_ONE = ALL_EXTENSIONS.filter(x => x !== 'WEBGL_multi_draw');
/** From now on grass is planted until all of it is there, however slow this machine is: what is drawn does not depend on the clock. */
const untimed = ({ engine }: Bench) => { engine.setQuality({ ...engine.quality, name: 'fixed' }); engine.resize(1280, 720); };
describe.skipIf(!canServe)('the whole light way without WebGPU', () => {
  let b: Bench; beforeAll(async () => { b = await bench([...MODELS, 'event']); for (let i = 0; i < 12; i++) b.frame(300 + i * 0.4, i === 0); }, 60000); afterAll(() => b?.engine.destroy());
  it('runs without a complaint', () => { expect(b.errors).toEqual([]); expect(b.engine.quality.lite).toBe(true); expect(b.fake.calls.get('WEBGL_multi_draw.multiDrawElementsInstancedWEBGL')).toBeGreaterThan(50); expect(b.fake.calls.get('blitFramebuffer')).toBe(12); });
  it('never reads a texture into which it draws, not even another level of it: the web view of Android refuses that', async () => {
    expect(b.fake.loops).toBe(0); expect(b.fake.calls.get('copyTexSubImage2D')).toBeGreaterThan(200);
    // and the check itself sees such a draw
    const f = fakeGl(), g = f.gl, t = g.createTexture()!, p = g.createProgram()!, w = g.createFramebuffer()!; g.useProgram(p); g.uniform1i(g.getUniformLocation(p, 't'), 3); g.activeTexture(g.TEXTURE0 + 3); g.bindTexture(g.TEXTURE_2D, t); g.bindFramebuffer(g.FRAMEBUFFER, w); g.framebufferTexture2D(g.FRAMEBUFFER, g.COLOR_ATTACHMENT0, g.TEXTURE_2D, t, 1);
    g.drawArrays(g.TRIANGLES, 0, 3); expect(f.loops).toBe(1); g.bindTexture(g.TEXTURE_2D, g.createTexture()); g.drawArrays(g.TRIANGLES, 0, 3); expect(f.loops).toBe(1);
  });
  it('never asks for some levels of a texture only, because phones fetch texels of the largest one all the same: whoever wants a smaller level gets a copy of it', () => {
    const { g } = b.engine, D = g.device, t = D.createTexture({ size: [16, 16], format: 'rgba8unorm', usage: T.sampled | T.copyDst | T.target, mipLevelCount: 4 }), out = D.createTexture({ size: [4, 4], format: 'rgba8unorm', usage: T.target });
    const pass = screenPass(g, 'peek', '@group(0) @binding(0) var src: texture_2d<f32>;\n@fragment fn fs(i: FS) -> @location(0) vec4f { return textureLoad(src, vec2i(i.pos.xy), 0); }', ['rgba8unorm'], ['tex-uf']), log = b.fake.log; log.length = 0; b.fake.loud = true;
    for (const level of [0, 2]) { const e = D.createCommandEncoder(), p = e.beginRenderPass({ colorAttachments: [{ view: out.createView(), loadOp: 'clear', storeOp: 'store' }] }); pass.draw(p, pass.bind([t.createView({ baseMipLevel: level, mipLevelCount: 1 })])); p.end(); g.queue.submit([e.finish()]); } b.fake.loud = false;
    const G = b.fake.gl, own = (t as unknown as { gl: unknown }).gl, at = (f: (k: string, a: unknown[]) => boolean) => log.findIndex(([k, a]) => f(k, a)), draws = log.flatMap(([k], i) => (/^draw/.test(k) ? [i] : [])), seen = draws.map(i => log.slice(0, i).findLast(([k, a]) => k === 'bindTexture' && a[0] === G.TEXTURE_2D)![1][1]);
    expect(draws.length).toBe(2); expect(seen[0]).toBe(own); expect(seen[1]).not.toBe(own); const from = at((k, a) => k === 'framebufferTexture2D' && a[3] === own && a[4] === 2), copy = at(k => k === 'copyTexSubImage2D'); expect(from).toBeGreaterThan(draws[0]); expect(copy).toBeGreaterThan(from); expect(draws[1]).toBeGreaterThan(copy); expect(log[copy][1].slice(-2)).toEqual([4, 4]); t.destroy(); out.destroy();
    expect(b.fake.calls.get('texParameteri')).toBeGreaterThan(20); expect(b.fake.shifted).toBe(0); const f = fakeGl(); f.gl.texParameteri(f.gl.TEXTURE_2D, f.gl.TEXTURE_BASE_LEVEL, 1); expect(f.shifted).toBe(1);
  });
  it('leaves no texture hanging in a frame when it deletes it: a driver that knows textures by their numbers would go on reading the old one', () => {
    expect(b.fake.calls.get('deleteTexture')).toBeGreaterThan(10); expect(b.fake.left).toBe(0); b.engine.resize(900, 500); b.frame(306); b.engine.resize(1280, 720); b.frame(306.4); expect(b.fake.left).toBe(0);
    const f = fakeGl(), g = f.gl, t = g.createTexture()!, w = g.createFramebuffer()!; g.bindFramebuffer(g.READ_FRAMEBUFFER, w); g.framebufferTexture2D(g.READ_FRAMEBUFFER, g.COLOR_ATTACHMENT0, g.TEXTURE_2D, t, 0); g.deleteTexture(t); expect(f.left).toBe(1);
  });
  it('gives back what it has copied aside while loading', async () => { const g = b.engine.g.gl!, before = g.memory().textures; await new Promise(ok => setTimeout(ok, 3300)); expect(g.memory().textures).toBeLessThanOrEqual(before); });
  it('takes textures of half the size where nothing packs them', () => { const m = b.engine.g.gl!.memory(), mb = (n: number) => n / 1048576; expect(mb(m.textures)).toBeLessThan(160); expect(mb(m.buffers)).toBeLessThan(85); expect(mb(m.targets)).toBeLessThan(90); });          // 31 of them are the ground around the lens and 11 its grain (rings.ts), which stand in for 31 of tiles
  it('leaves thin trunks and blades enough pixels: as many as with WebGPU, and where nothing packs textures half of them, cut by the same rule', async () => {
    const look = async (able: boolean) => {
      const wide = new Map<string, number>(), x = await bench([...MODELS, 'gull'], undefined, 2, null, g => { if (able) packerOf(g).able = () => true; const make = g.device.createTexture; g.device.createTexture = d => { wide.set(d.label!, (d.size as number[])[0]); return make(d); }; });
      const all = ['oak_a/leaves/color-cut', 'shrubs/leaves/color-cut', 'grass/grass_blades/color-cut', 'gull/gull_wing/color-cut', 'rider_a/hair/color-cut', 'oak_a/bark/color', 'rider_a/shirt/color'].map(n => wide.get(n)), cut = x.fake.shaders.filter(s => /\bmip\w* \+ 1\.0\)/.test(s.code)).length; x.engine.destroy(); return [...all, cut > 0];
    };
    expect(await look(true)).toEqual([1024, 1024, 1024, 1024, 512, 512, 1024, false]); expect(await look(false)).toEqual([512, 512, 512, 512, 256, 256, 512, true]);
  }, 60000);
  it('writes only what GLSL ES 3.00 knows', () => { expect(b.fake.shaders.length).toBeGreaterThan(30); for (const s of b.fake.shaders) { expect(s.code.startsWith('#version 300 es')).toBe(true); expect(s.code).not.toMatch(/gl_SampleMask|textureGather|\bbuffer\b|image2D|loop_init/); } });
  it('leaves nothing open that the language leaves open: steps between falling edges are written out', () => { const all = b.fake.shaders.map(s => s.code); expect(all.filter(c => /\bsmoothstep\(/.test(c))).toEqual([]); const own = all.filter(c => c.includes(' eased(')); expect(own.length).toBeGreaterThan(10); for (const c of own) { expect(c.indexOf('float eased(float a')).toBeLessThan(c.indexOf('void main()')); expect(c.match(/float eased\(float a/g)!.length).toBe(1); } });
  it('asks for no more than every device has', () => { const n = (c: string, r: RegExp) => (c.match(r) ?? []).length; for (const s of b.fake.shaders) { expect(n(s.code, /^uniform .*sampler.*;$/gm)).toBeLessThanOrEqual(16); expect(n(s.code, /^(smooth|flat) (in|out) /gm)).toBeLessThanOrEqual(15); expect(n(s.code, /^layout\(std140\) uniform /gm)).toBeLessThanOrEqual(12); } });
  it('makes nothing new from picture to picture', async () => {
    for (let i = 0; i < 24; i++) { b.frame(305 + i * 0.4); await new Promise(ok => setTimeout(ok, 4)); } b.fake.reset(); for (let i = 0; i < 7; i++) { b.frame(314.6 + i * 0.01); await new Promise(ok => setTimeout(ok, 4)); } expect(b.fake.made).toBe(0); expect(b.fake.calls.get('readPixels')).toBeGreaterThan(0);
  });
  it('says nothing twice', () => {
    b.fake.reset(); b.fake.loud = true; b.frame(315); b.fake.loud = false; const now = new Map<string, unknown>(); let twice = 0, unit = -1; for (const [k, a] of b.fake.log) { const key = { useProgram: 'p', bindVertexArray: 'v', depthFunc: 'd', depthMask: 'm', frontFace: 'f', bindSampler: `s${a[0]}`, bindBufferBase: `u${a[1]}`, activeTexture: 'a', blendFuncSeparate: 'b', clearColor: 'c', clearDepth: 'z', bindFramebuffer: a[0] === b.fake.gl.FRAMEBUFFER ? 'w' : '' }[k]; if (k === 'bindTexture') { const key = `t${unit} ${a[0]}`; if (now.get(key) === a[1]) twice++; now.set(key, a[1]); continue; } if (k === 'activeTexture') unit = a[0] as number; if (!key) continue; const v = /^(blendFunc|clearColor)/.test(k) ? a.join() : a[a.length - 1]; if (now.has(key) && now.get(key) === v) twice++; now.set(key, v); } expect(twice).toBe(0);
  });
  it('takes few calls for a picture, also where every piece needs one', async () => {
    const count = (x: Bench) => { untimed(x); x.frame(330, true); for (let i = 0; i < 24; i++) x.frame(330 + Math.min(i, 5) * 0.3); x.fake.reset(); for (let i = 0; i < 6; i++) x.frame(332 + i * 0.3); return x.fake.sum() / 6; }, many = count(b), x = await bench(MODELS, ONE_BY_ONE); x.fake.loud = true; const single = count(x), pieces = x.fake.drew.length / 6; x.engine.destroy();
    expect(many).toBeLessThan(260); expect(pieces).toBeGreaterThan(30); expect(single - many).toBeLessThan(pieces);
  });
  it('draws with every piece exactly the things that were chosen for it, in the camera and in both shadow boxes', async () => {
    for (const how of [ALL_EXTENSIONS, ONE_BY_ONE]) {
      const x = await bench(MODELS, how, undefined, null, undefined, /shade-/), { scene, lib } = x.engine.shared, names = scene.instances.names; expect(x.engine.g.gl!.many).toBe(how === ALL_EXTENSIONS); untimed(x); for (let i = 0; i < 5; i++) x.frame(300 + i, i === 0); x.fake.reset(); x.fake.loud = true; x.frame(305, true); x.fake.loud = false;
      // levels of a model may share what is drawn
      const want = new Map<string, { view: number; model: string; lod: number; n: number; tris: number }>(), got = new Map<string, number>(), all = x.fake.drew.filter(d => d.kind === 'still'); for (const o of await scene.tally()) { const l = lib.models.get(o.model)?.lods[o.lod]; if (!l) continue; const k = `${o.view} ${(o.view ? l.casts : l.prims)[0].mesh}`, w = want.get(k); if (w) { w.n += o.n; w.tris += o.tris; } else want.set(k, { ...o }); } expect(want.size).toBeGreaterThan(45);
      for (const d of all) {
        const o = want.get(`${d.view} ${d.mesh}`)!; expect(o, `mesh ${d.mesh} in view ${d.view}`).toBeDefined(); expect(d.ids.length).toBe(o.n); expect(new Set(d.ids).size).toBe(o.n); for (const r of d.rows) expect(names[r[9]]).toBe(o.model);
        const prim = lib.models.get(o.model)!.lods[o.lod][d.view ? 'casts' : 'prims'].find(p => p.first === d.first)!; expect(prim.count).toBe(d.count); if (!d.view) expect(d.material).toBe(prim.mat.number); if (!prim.mat.glass) got.set(`${d.view} ${d.mesh}`, (got.get(`${d.view} ${d.mesh}`) ?? 0) + d.count / 3 * d.ids.length);
      } for (const [k, o] of want) expect(got.get(k), k).toBe(o.tris); expect(x.fake.drew.filter(d => d.kind === 'grass' && !d.view).length).toBeGreaterThan(10); x.engine.destroy();
    }
  }, 60000);
  it('puts everything that moves at its own place and gives it its own colours, however many there are of a kind and whatever is drawn before it', async () => {
    // as the models come in their files, so that all of a kind are drawn at one level
    const b = await bench([...MODELS, 'event'], undefined, 2, null, undefined, /coarse/), { scene, lib } = b.engine.shared, done = serve([...MODELS, 'event']); try { await lib.add('event', { maxTexture: 16, shrink: true }); lib.flush(); } finally { done(); }
    // the cloth of a balloon can be seen from both sides, all the others only from outside
    expect(lib.models.get('balloon_a')!.lods[0].prims.some(p => p.mat.twoSided && !p.mat.cutout)).toBe(true); const ofMesh = new Map([...lib.models].flatMap(([n, m]) => m.lods.map(l => [l.prims[0].mesh!, n] as const)));
    const { begin } = scene, things = ['wagon', 'balloon_a', 'van', 'wagon', 'pickup', 'wagon'], places = new Map<string, number[]>(), tint = (name: string) => [name.length / 32, name.charCodeAt(0) / 256, 0.5];
    scene.begin = () => { begin(); places.clear(); things.forEach((model, i) => { const p = b.track.at(335 + i * 6), m = Float32Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, p.x, p.y, p.z, 1); places.set(model, [...places.get(model) ?? [], m[12]].sort((a, c) => a - c)); scene.add({ model, m, prev: m }); });
      for (let i = 0; i < 2; i++) { const p = b.track.at(326 + i * 4), joints = new Float32Array(24 * 4 * (i + 1)).fill(i + 1); scene.addSkinned({ model: 'rider_a', joints, prev: joints, tints: tint, flutter: 0.25 + i, lod: 1, center: [p.x, p.y + 1, p.z] }); } };
    const parts = lib.models.get('rider_a')!.lods[1].prims; for (let i = 0; i < 8; i++) {
      b.fake.reset(); b.fake.loud = true; b.frame(320); b.fake.loud = false; const moving = b.fake.drew.filter(d => d.kind === 'moving'), boned = b.fake.drew.filter(d => d.kind === 'boned'); expect(moving.length).toBeGreaterThan(12); expect(boned.length).toBeGreaterThan(6);
      for (const d of moving) { const model = ofMesh.get(d.mesh)!; expect(d.rows.map(r => r[3]).sort((a, c) => a - c).filter(v => !places.get(model)!.some(p => Math.abs(p - v) < 1e-3)), model).toEqual([]); if (!d.view) expect(d.rows.length).toBe(places.get(model)!.length); }
      for (const d of boned) { expect(d.rows.map(r => r[16]).sort()).toEqual([0.25, 1.25]); const [p, q] = d.rows.map(r => r[17]).sort((a, c) => a - c); expect(p).toBe(0); expect(q).toBeGreaterThan(0); if (!d.view) for (const r of d.rows) expect(r.slice(12, 15)).toEqual([...Float32Array.from(tint(parts.find(x => x.first === d.first)!.mat.name))]); }
      if (i % 2) things.unshift(things.pop()!);
    } scene.begin = begin; b.engine.destroy();
  }, 60000);
  it('goes on without what a driver does not take, unless there is no picture without it', async () => {
    const x = await bench(MODELS, undefined, 2, /\bglows_t\(/); expect(x.errors.length).toBe(1); expect(x.errors[0]).toMatch(/^WebGL: glows/); const { begin, orb } = x.engine.glows; x.engine.glows.begin = () => { begin(); orb([0, 0, 0], 1, [1, 1, 1]); }; x.fake.loud = true; x.frame(300, true); x.frame(300); expect(x.errors.length).toBe(1); expect(x.fake.calls.get('blitFramebuffer')).toBe(2);
    expect(x.fake.log.filter(([k, a]) => k === 'useProgram' && (a[0] as { codes: string[] }).codes.some(c => /\bglows_t\(/.test(c)))).toEqual([]); x.engine.destroy(); await expect(bench(MODELS, undefined, 2, /\bhSmooth\(/)).rejects.toThrow(/^WebGL: terrain/);
  }, 60000);
  it('draws every picture but the last one upside down', () => { const v = b.fake.shaders.filter(s => s.code.includes('gl_Position = _tmp')); expect(v.filter(s => !s.code.includes('gl_Position.y = -gl_Position.y;')).length).toBe(1); });
});
