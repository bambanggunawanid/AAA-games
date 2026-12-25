/** Thin helpers over WebGPU: device set-up, layouts from short descriptions, full-screen passes, texture upload with mips.
 *  Where there is no WebGPU, gl/device.ts stands in for the device; then its names (GPUBuffer, ...) do not exist either, so nothing may ask for them. */
import type { Extra } from './gl/device.ts';

export interface Gpu {
  device: GPUDevice; queue: GPUQueue; format: GPUTextureFormat; hdr: GPUTextureFormat;
  /** Rewrites every shader before it is compiled; set by the light way of drawing. */
  patch?: (code: string) => string;
  /** The block compression this chip reads: desktop, or tablets and phones. */
  pack: 'bc' | 'mobile' | null; timestamps: boolean; adapter: string; software: boolean; /** Resolves when nothing more can be drawn, whoever has ended it. */ lost: Promise<GPUDeviceLostInfo>;
  /** Set where WebGL 2 stands in for WebGPU: only the light way of drawing, no compute, things are chosen and grass is planted in JavaScript. */
  gl?: Extra;
}

export class Unsupported extends Error {}

/** The graphics card through WebGPU, or else through WebGL 2 on `second.canvas`. `first`: the other way round. `force`: WebGL or nothing. `plain` leaves out what few phones have, for tests. */
export async function createGpu(onError: (msg: string, outOfMemory: boolean) => void, only?: 'mobile' | 'none', second?: { canvas: HTMLCanvasElement; first?: boolean; force?: boolean; plain?: boolean }): Promise<Gpu> {
  const webgl = async () => (second ? (await import('./gl/device.ts')).createGl(second.canvas, onError, second.plain, only) : null), early = second?.first || second?.force;
  if (early) { const g = await webgl(); if (g) return g; if (second.force) throw new Unsupported('webgl'); }
  try { const g = await openWebGpu(onError, only); if (early && !second.canvas.getContext('webgpu')) throw new Unsupported('canvas'); return g; }          // a canvas that WebGL has opened in vain is of no use any more
  catch (e) { const g = early ? null : await webgl(); if (g) return g; throw e; }
}
async function openWebGpu(onError: (msg: string, outOfMemory: boolean) => void, only?: 'mobile' | 'none'): Promise<Gpu> {
  if (!('gpu' in navigator) || !navigator.gpu) throw new Unsupported('webgpu');
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (!adapter) throw new Unsupported('adapter');
  const want = [...(only ? [] : ['texture-compression-bc']), ...(only !== 'none' ? ['texture-compression-astc', 'texture-compression-etc2'] : []), 'timestamp-query', 'rg11b10ufloat-renderable', 'float32-filterable'] as GPUFeatureName[];
  const requiredFeatures = want.filter(f => adapter.features.has(f));
  const lim = adapter.limits, requiredLimits: Record<string, number> = {};
  for (const k of ['maxBufferSize', 'maxStorageBufferBindingSize'] as const) requiredLimits[k] = Math.min(lim[k], 512 << 20);
  const device = await adapter.requestDevice({ requiredFeatures, requiredLimits });
  device.addEventListener('uncapturederror', e => { const x = (e as GPUUncapturedErrorEvent).error; onError(x.message, x instanceof GPUOutOfMemoryError); });
  const info = adapter.info, name = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' ');
  return {
    device, queue: device.queue, format: navigator.gpu.getPreferredCanvasFormat(),
    hdr: device.features.has('rg11b10ufloat-renderable') ? 'rg11b10ufloat' : 'rgba16float',
    pack: device.features.has('texture-compression-bc') ? 'bc' : device.features.has('texture-compression-astc') && device.features.has('texture-compression-etc2') ? 'mobile' : null, timestamps: device.features.has('timestamp-query'),
    adapter: name, software: /swiftshader|llvmpipe|basic render/i.test(name), lost: device.lost,
  };
}

/* ---------- bind group layouts from words ---------- */

const V = 1, F = 2, C = 4;      // GPUShaderStage bits
export type Slot = 'uniform' | 'uniform-dyn' | 'read' | 'write' | 'tex' | 'tex-uf' | 'depth' | 'array' | 'depth-array' | '3d' | 'cube' | 'uint'
  | 'samp' | 'samp-cmp' | 'samp-nf' | `out:${GPUTextureFormat}` | `out3:${GPUTextureFormat}` | `outa:${GPUTextureFormat}`;

export function layoutEntry(s: Slot, binding: number, vis: number): GPUBindGroupLayoutEntry {
  const e: GPUBindGroupLayoutEntry = { binding, visibility: vis };
  if (s === 'uniform') e.buffer = { type: 'uniform' };
  else if (s === 'uniform-dyn') e.buffer = { type: 'uniform', hasDynamicOffset: true };
  else if (s === 'read') e.buffer = { type: 'read-only-storage' };
  else if (s === 'write') { e.buffer = { type: 'storage' }; e.visibility = vis & ~V; }
  else if (s === 'tex') e.texture = {};
  else if (s === 'tex-uf') e.texture = { sampleType: 'unfilterable-float' };
  else if (s === 'uint') e.texture = { sampleType: 'uint' };
  else if (s === 'depth') e.texture = { sampleType: 'depth' };
  else if (s === 'array') e.texture = { viewDimension: '2d-array' };
  else if (s === 'depth-array') e.texture = { sampleType: 'depth', viewDimension: '2d-array' };
  else if (s === '3d') e.texture = { viewDimension: '3d' };
  else if (s === 'cube') e.texture = { viewDimension: 'cube' };
  else if (s === 'samp') e.sampler = { type: 'filtering' };
  else if (s === 'samp-cmp') e.sampler = { type: 'comparison' };
  else if (s === 'samp-nf') e.sampler = { type: 'non-filtering' };
  else {
    const [k, f] = s.split(':'); e.visibility = vis & ~V;
    e.storageTexture = { access: 'write-only', format: f as GPUTextureFormat, viewDimension: k === 'out3' ? '3d' : k === 'outa' ? '2d-array' : '2d' };
  }
  return e;
}
export const layout = (g: Gpu, label: string, slots: Slot[], vis = V | F | C) =>
  g.device.createBindGroupLayout({ label, entries: slots.map((s, i) => layoutEntry(s, i, vis)) });

export type Res = GPUBuffer | GPUTexture | GPUTextureView | GPUSampler | GPUBufferBinding;
const asResource = (r: Res): GPUBindingResource => ('getMappedRange' in r ? { buffer: r } : 'createView' in r ? r.createView() : r);
export const bind = (g: Gpu, l: GPUBindGroupLayout, res: Res[], label?: string) =>
  g.device.createBindGroup({ label, layout: l, entries: res.map((r, i) => ({ binding: i, resource: asResource(r) })) });

/* ---------- shaders ---------- */

const pending: Promise<void>[] = [];
export function shader(g: Gpu, label: string, code: string): GPUShaderModule {
  if (g.patch) code = g.patch(code);
  const m = g.device.createShaderModule({ label, code });
  pending.push(m.getCompilationInfo().then(i => {
    const bad = i.messages.filter(x => x.type === 'error');
    if (bad.length) {
      const lines = code.split('\n');
      throw new Error(`shader ${label}: ` + bad.slice(0, 4).map(x => `${x.message}\n  ${x.lineNum}: ${(lines[x.lineNum - 1] ?? '').trim()}`).join('\n'));
    }
  }));
  return m;
}
/** Rejects with a readable message if any shader so far failed to compile. */
export async function shadersReady() {
  const bad = (await Promise.allSettled(pending.splice(0))).flatMap(r => (r.status === 'rejected' ? [String(r.reason.message)] : []));
  if (bad.length) throw new Error(bad.join('\n'));
}

export const FULLSCREEN = /* wgsl */`
struct FS { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
@vertex fn vs(@builtin(vertex_index) i: u32) -> FS {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return FS(vec4f(p * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), p);
}
`;

export interface ScreenPass { layout: GPUBindGroupLayout; pipeline: GPURenderPipeline; bind(res: Res[]): GPUBindGroup; draw(p: GPURenderPassEncoder, ...groups: GPUBindGroup[]): void }
/** A full-screen triangle. `before` are layouts for the groups ahead of the pass's own group (usually the frame group). */
type ScreenArgs = [label: string, code: string, formats: (GPUTextureFormat | GPUColorTargetState)[], slots: Slot[], before?: GPUBindGroupLayout[], o?: Partial<GPURenderPipelineDescriptor> & { entry?: string; vertexEntry?: string; constants?: Record<string, number> }];
function screenParts(g: Gpu, [label, code, formats, slots, before = [], o = {}]: ScreenArgs) {
  const l = layout(g, label, slots, o.vertexEntry ? V | F : F), module = shader(g, label, FULLSCREEN + code), desc: GPURenderPipelineDescriptor = {
    label, layout: g.device.createPipelineLayout({ bindGroupLayouts: [...before, l] }), vertex: { module, entryPoint: o.vertexEntry ?? 'vs' },
    fragment: { module, entryPoint: o.entry ?? 'fs', targets: formats.map(f => (typeof f === 'string' ? { format: f } : f)), constants: o.constants },
    primitive: { topology: 'triangle-list' }, depthStencil: o.depthStencil, multisample: o.multisample,
  };
  return { desc, wrap: (pipeline: GPURenderPipeline): ScreenPass => ({ layout: l, pipeline, bind: res => bind(g, l, res, label), draw(p, ...groups) { p.setPipeline(pipeline); groups.forEach((b, i) => p.setBindGroup(i, b)); p.draw(3); } }) };
}
export function screenPass(g: Gpu, ...a: ScreenArgs): ScreenPass { const p = screenParts(g, a); return p.wrap(g.device.createRenderPipeline(p.desc)); }
/** The same, compiled beside the running frames: nothing stutters, and it is ready a little later. */
export async function screenPassLater(g: Gpu, ...a: ScreenArgs): Promise<ScreenPass> { const p = screenParts(g, a); return p.wrap(await g.device.createRenderPipelineAsync(p.desc)); }

export interface ComputePass { layout: GPUBindGroupLayout; pipeline: GPUComputePipeline; bind(res: Res[]): GPUBindGroup }
export function computePass(g: Gpu, label: string, code: string | GPUShaderModule, slots: Slot[], before: GPUBindGroupLayout[] = [], entry = 'main', constants?: Record<string, number>): ComputePass {
  const l = layout(g, label, slots, C), module = typeof code === 'string' ? shader(g, label, code) : code;
  const pipeline = g.device.createComputePipeline({ label, layout: g.device.createPipelineLayout({ bindGroupLayouts: [...before, l] }), compute: { module, entryPoint: entry, constants } });
  return { layout: l, pipeline, bind: res => bind(g, l, res, label) };
}

/* ---------- resources ---------- */

export const U = { copySrc: 4, copyDst: 8, index: 16, vertex: 32, uniform: 64, storage: 128, indirect: 256, query: 512, mapRead: 1 } as const;
export const T = { copySrc: 1, copyDst: 2, sampled: 4, storage: 8, target: 16 } as const;

export function buffer(g: Gpu, label: string, data: ArrayBufferView | number, usage: number): GPUBuffer {
  const size = typeof data === 'number' ? data : data.byteLength;
  const b = g.device.createBuffer({ label, size: Math.max(16, (size + 3) & ~3), usage: usage | U.copyDst, stream: typeof data === 'number' } as GPUBufferDescriptor);     // the last one is for gl/device.ts: it will be written again and again
  if (typeof data !== 'number' && data.byteLength) write(g, b, 0, data);
  return b;
}
export function write(g: Gpu, b: GPUBuffer, at: number, d: ArrayBufferView, bytes = d.byteLength) {
  g.queue.writeBuffer(b, at, d.buffer as ArrayBuffer, d.byteOffset, (bytes + 3) & ~3);
}
export function target(g: Gpu, label: string, w: number, h: number, format: GPUTextureFormat, usage = T.sampled | T.target, mips = 1, layers = 1) {
  return g.device.createTexture({ label, size: [Math.max(1, w), Math.max(1, h), layers], format, usage, mipLevelCount: mips });
}
export function dataTexture(g: Gpu, label: string, w: number, h: number, format: GPUTextureFormat, data: ArrayBufferView, bpp: number, extra = 0) {
  const t = g.device.createTexture({ label, size: [w, h], format, usage: T.sampled | T.copyDst | extra });
  g.queue.writeTexture({ texture: t }, data.buffer as ArrayBuffer, { offset: data.byteOffset, bytesPerRow: w * bpp, rowsPerImage: h }, [w, h]);
  return t;
}

/* ---------- mip chains ---------- */

const mipCache = new WeakMap<GPUDevice, Map<string, { l: GPUBindGroupLayout; p: GPURenderPipeline; s: GPUSampler }>>();
/** Fills all mips by 4-tap averaging. `normals` keeps normal maps unit length, `cut` weights colour by alpha so cut-out edges stay clean. */
export function generateMips(g: Gpu, t: GPUTexture, kind: 'colour' | 'normal' | 'cut' = 'colour', enc?: GPUCommandEncoder) {
  if (t.mipLevelCount < 2) return;
  let per = mipCache.get(g.device); if (!per) mipCache.set(g.device, per = new Map());
  const key = t.format + kind; let m = per.get(key);
  if (!m) {
    const body = kind === 'normal'
      ? `let n = vec3f(c.xy * 2.0 - 1.0, 0.0); let l = length(n.xy); let xy = select(n.xy, n.xy / l, l > 1.0);
         return vec4f(xy * 0.5 + 0.5, c.z, c.w);`
      : kind === 'cut' ? `let a = textureGather(3, src, s, i.uv); let r = textureGather(0, src, s, i.uv); let gg = textureGather(1, src, s, i.uv); let b = textureGather(2, src, s, i.uv);
         let w = a + 0.02; let k = 1.0 / dot(w, vec4f(1.0)); return vec4f(dot(r, w) * k, dot(gg, w) * k, dot(b, w) * k, dot(a, vec4f(0.25)));`
      : 'return c;';
    const p = screenPass(g, `mip ${key}`, `@group(0) @binding(0) var src: texture_2d<f32>; @group(0) @binding(1) var s: sampler;
      @fragment fn fs(i: FS) -> @location(0) vec4f { let c = textureSampleLevel(src, s, i.uv, 0.0); ${body} }`, [t.format], ['tex', 'samp']);
    m = { l: p.layout, p: p.pipeline, s: g.device.createSampler({ minFilter: 'linear', magFilter: 'linear' }) }; per.set(key, m);
  }
  const own = !enc; enc ??= g.device.createCommandEncoder({ label: 'mips' });
  for (let layer = 0; layer < t.depthOrArrayLayers; layer++) for (let i = 1; i < t.mipLevelCount; i++) {
    const view = (l: number) => t.createView({ dimension: '2d', baseMipLevel: l, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1 });
    const r = enc.beginRenderPass({ colorAttachments: [{ view: view(i), loadOp: 'clear', storeOp: 'store' }] });
    r.setPipeline(m.p); r.setBindGroup(0, bind(g, m.l, [view(i - 1), m.s])); r.draw(3); r.end();
  }
  if (own) g.queue.submit([enc.finish()]);
}
export const mipCount = (w: number, h: number) => 1 + Math.floor(Math.log2(Math.max(w, h)));
