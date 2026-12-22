/** Placed objects (GPU culled, detail levels, indirect draws) and moving objects (cars, boards, riders, gulls). */
import { type Gpu, type Slot, U, bind, buffer, computePass, layout, shader, write } from './gpu.ts';
import type { Files } from './files.ts';
import { type Library, type Material, type Model, SKIN_LAYOUT, VERTEX_LAYOUT } from './models.ts';
import { ARGS, CULL, OBJECTS } from './wgsl/objects.ts';
import { DEPTH, G_FORMATS } from './wgsl/gbuffer.ts';
import { type Mat4, type V3, quat, rng } from './math.ts';

export const VIEW_SLOTS: Slot[] = ['uniform', 'read', 'read', 'read'];
export const CASCADES = 4;
const MAX_DYN = 512, MAX_JOINTS = 24 * 64 * 2 * 3;

export interface InstanceFile { types: string[]; count: number; pos: number[]; quat: number[]; scale: number[]; type: number[]; tint: number[] }

/** Distances (metres, at scale 1 and a 60 degree lens) where detail levels end, last = gone; and how far a shadow stretches the culling sphere. */
const RANGES: [RegExp, number[], number][] = [
  [/^(oak|cypress)/, [24, 62, 150, 9000], 1.1], [/^(shrub|agave)/, [9, 30, 520], 1.1], [/^cliff/, [22, 75, 2600], 1.1], [/^outcrop/, [18, 60, 2200], 1.1], [/^seastack/, [160, 600, 12000], 1.05],
  [/^rock/, [7, 26, 420], 1.1], [/^pebbles/, [5, 16, 70], 1], [/^pole/, [22, 1600], 1], [/^(sign|chevron|delineator|cone|mailbox|trash|boulder)/, [16, 420], 1], [/^(guardrail|fence)/, [16, 700], 1],
  [/^bridge/, [260, 9000], 1.1], [/^(wagon|van|pickup)/, [16, 55, 900], 1.05], [/.*/, [40, 160, 2500], 1.05],
];

export interface DynDraw { model: string; m: Mat4; prev: Mat4; tint?: number[]; extra?: number[]; lod?: number; shadow?: boolean }
export interface SkinDraw { model: string; joints: Float32Array; prev: Float32Array; tints: (name: string) => number[]; flutter: number; lod: number; center: V3; shadow?: boolean }

export interface Scene {
  viewLayout: GPUBindGroupLayout;
  instances: { file: InstanceFile; buffer: GPUBuffer; names: string[] };
  /** Objects that move or change this frame. Call before `prepare`. */
  begin(): void; add(d: DynDraw): void; addSkinned(d: SkinDraw): void;
  prepare(enc: GPUCommandEncoder, planes: Float32Array, cascades: Mat4[], active: boolean[], eye: V3, lodScale: number): void;
  setView(slot: number, m: Mat4, opts?: number[]): void;
  viewGroup(slot: number): GPUBindGroup;
  draw(p: GPURenderPassEncoder): void;
  drawShadow(p: GPURenderPassEncoder, cascade: number): void;
  /** Transparent parts (glass), for the forward pass, with a pipeline the caller made from `glassVertex`. */
  drawGlass(p: GPURenderPassEncoder, pipes: { inst: GPURenderPipeline; dyn: GPURenderPipeline; skin: GPURenderPipeline }): void;
  /** Group 0 for the recorded draws; call when the frame group is made anew. */
  setFrame(group: GPUBindGroup): void;
  readonly count: number;
}

export async function loadInstances(files: Files): Promise<InstanceFile> { return files.json<InstanceFile>('world/instances.json'); }

export function createScene(g: Gpu, lib: Library, file: InstanceFile, frameLayout: GPUBindGroupLayout, shadowFormat: GPUTextureFormat): Scene {
  const used = [...new Set(file.type)].map(t => file.types[t]).filter(n => lib.models.has(n)), index = new Map(used.map((n, i) => [n, i])), models = used.map(n => lib.models.get(n)!);
  const keep: number[] = []; for (let i = 0; i < file.count; i++) if (index.has(file.types[file.type[i]])) keep.push(i);
  const n = keep.length, data = new ArrayBuffer(Math.max(1, n) * 48), f = new Float32Array(data), u = new Uint32Array(data), per = new Uint32Array(Math.max(1, used.length)), rnd = rng(11);
  keep.forEach((i, k) => {
    const o = k * 12, t = index.get(file.types[file.type[i]])!; per[t]++;
    f[o] = file.pos[i * 3] / 100; f[o + 1] = file.pos[i * 3 + 1] / 100; f[o + 2] = file.pos[i * 3 + 2] / 100; f[o + 3] = file.scale[i] / 1000;
    const q = quat.norm([file.quat[i * 4], file.quat[i * 4 + 1], file.quat[i * 4 + 2], file.quat[i * 4 + 3]]); f.set(q, o + 4); u[o + 8] = file.tint[i] ?? 0xffffff; u[o + 9] = t; f[o + 10] = rnd(); f[o + 11] = /^(oak|cypress|shrub|agave)/.test(used[t]) ? 1 : 0;
  });
  const instBuf = buffer(g, 'instances', new Uint8Array(data), U.storage);

  // lists: kind x (camera + cascades) x lod
  const kinds = new ArrayBuffer(Math.max(1, used.length) * 48), kf = new Float32Array(kinds), ku = new Uint32Array(kinds), slots = Math.max(1, used.length) * 20, base = new Uint32Array(slots); let total = 0;
  interface Item { slot: number; prim: Model['lods'][0]['prims'][0]; at: number; index: number }
  const items: Item[][] = [[], [], [], [], []], draws: number[] = [], glass: Item[] = [];
  used.forEach((name, k) => {
    const m = models[k], [, r, sh] = RANGES.find(([re]) => re.test(name))!, L = Math.min(4, m.lods.length), lod = [1e9, 1e9, 1e9, r[r.length - 1]]; for (let i = 0; i < L - 1; i++) lod[i] = r[Math.min(i, r.length - 2)];
    const small = m.radius < 1 && /^(rock|pebbles)/.test(name);
    kf.set([...m.center, m.radius, ...lod], k * 12); ku[k * 12 + 8] = L; ku[k * 12 + 9] = small && name === 'pebbles_a' ? 0 : 1; kf[k * 12 + 10] = sh;
    for (let v = 0; v < 5; v++) for (let l = 0; l < 4; l++) {
      const s = k * 20 + v * 4 + l; base[s] = total; if (l >= L) continue; total += per[k];
      for (const prim of m.lods[l].prims) { const it = { slot: s, prim, at: base[s] * 4, index: draws.length / 4 }; if (prim.mat.glass) { if (v === 0) glass.push(it); else continue; } else items[v].push(it); draws.push(prim.count, prim.first, prim.base, s); }
    }
  });
  const list = buffer(g, 'visible', Math.max(4, total * 4), U.storage | U.vertex), counts = buffer(g, 'counts', slots * 4, U.storage), args = buffer(g, 'args', Math.max(20, draws.length / 4 * 20), U.storage | U.indirect), zero = new Uint32Array(slots);
  const cullPass = computePass(g, 'cull', CULL, ['uniform', 'read', 'read', 'read', 'write', 'write']), argPass = computePass(g, 'args', ARGS, ['read', 'read', 'write']);
  const cu = new Float32Array(24 + 64 + 8), cub = buffer(g, 'cull', cu.byteLength, U.uniform);
  const cg = cullPass.bind([cub, instBuf, buffer(g, 'kinds', new Uint8Array(kinds), U.storage), buffer(g, 'bases', base, U.storage), counts, list]), ag = argPass.bind([buffer(g, 'draws', new Uint32Array(draws.length ? draws : [0, 0, 0, 0]), U.storage), counts, args]);

  // moving things
  const dyn = new Float32Array(MAX_DYN * 32), dynBuf = buffer(g, 'moving', dyn.byteLength, U.storage), jt = new Float32Array(MAX_JOINTS * 4), jointBuf = buffer(g, 'joints', jt.byteLength, U.storage);
  let nd = 0, nj = 0; const dynItems: { prim: Item['prim']; at: number; shadow: boolean; skin: boolean }[] = [];
  const viewLayout = layout(g, 'view', VIEW_SLOTS, 1 | 2), views = Array.from({ length: CASCADES + 1 }, (_, i) => { const b = buffer(g, `view ${i}`, 80, U.uniform); return { b, d: new Float32Array(20), group: bind(g, viewLayout, [b, instBuf, dynBuf, jointBuf], `view ${i}`) }; });

  const module = shader(g, 'objects', OBJECTS), pl = g.device.createPipelineLayout({ bindGroupLayouts: [frameLayout, viewLayout, lib.layout] }), cache = new Map<string, GPURenderPipeline>();
  const idLayout: GPUVertexBufferLayout = { arrayStride: 4, stepMode: 'instance', attributes: [{ shaderLocation: 5, offset: 0, format: 'uint32' }] };
  const pipe = (kind: 'inst' | 'dyn' | 'skin', m: Material, shadow: boolean) => {
    const key = `${kind}${shadow ? 's' : 'g'}${m.cutout ? 'c' : ''}${m.twoSided ? '2' : ''}${m.rock ? 'r' : ''}`; let p = cache.get(key);
    if (!p) cache.set(key, p = g.device.createRenderPipeline({
      label: `objects ${key}`, layout: pl, vertex: { module, entryPoint: `vs_${kind}${shadow ? '_s' : ''}`, buffers: [VERTEX_LAYOUT, ...(kind === 'inst' ? [idLayout] : kind === 'skin' ? [SKIN_LAYOUT] : [])] },
      fragment: shadow ? (m.cutout ? { module, entryPoint: 'fs_s', targets: [] } : undefined) : { module, entryPoint: 'fs', targets: G_FORMATS.map(format => ({ format })), constants: { CUT: m.cutout ? 1 : 0, ROCK: m.rock ? 1 : 0 } },
      primitive: { topology: 'triangle-list', cullMode: m.twoSided || shadow ? 'none' : 'back' },
      depthStencil: shadow ? { format: shadowFormat, depthCompare: 'less', depthWriteEnabled: true, depthBias: 1, depthBiasSlopeScale: 1.5 } : { format: DEPTH, depthCompare: 'greater-equal', depthWriteEnabled: true },
    }));
    return p;
  };
  /** Everything about placed objects is decided on the GPU, so their draw calls are recorded once. */
  let recorded: GPURenderBundle[] | null = null;
  const record = (frameGroup: GPUBindGroup) => items.map((its, v) => {
    const b = g.device.createRenderBundleEncoder(v ? { colorFormats: [], depthStencilFormat: shadowFormat } : { colorFormats: G_FORMATS, depthStencilFormat: DEPTH });
    b.setBindGroup(0, frameGroup); b.setBindGroup(1, views[v].group); b.setVertexBuffer(0, lib.vertices()); b.setIndexBuffer(lib.indices(), 'uint32'); let lastP: GPURenderPipeline | null = null, lastM: Material | null = null;
    // solid before cut-out, near levels before far ones
    for (const it of [...its].sort((a, z) => a.prim.mat.order - z.prim.mat.order || (a.slot % 4) - (z.slot % 4))) {
      const p = pipe('inst', it.prim.mat, v > 0); if (p !== lastP) { b.setPipeline(p); lastP = p; } if (it.prim.mat !== lastM) { b.setBindGroup(2, it.prim.mat.group); lastM = it.prim.mat; }
      b.setVertexBuffer(1, list, it.at); b.drawIndexedIndirect(args, it.index * 20);
    }
    return b.finish();
  });

  const drawDyn = (p: GPURenderPassEncoder, shadow: boolean) => {
    p.setVertexBuffer(0, lib.vertices()); p.setIndexBuffer(lib.indices(), 'uint32');
    for (const it of dynItems) {
      if ((shadow && !it.shadow) || it.prim.mat.glass) continue; const kind = it.skin ? 'skin' : 'dyn'; p.setPipeline(pipe(kind, it.prim.mat, shadow)); if (it.skin) p.setVertexBuffer(1, lib.skins());
      p.setBindGroup(2, it.prim.mat.group); p.drawIndexed(it.prim.count, 1, it.prim.first, it.prim.base, it.at);
    }
  };
  const putMatrix = (o: number, m: ArrayLike<number>) => { for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) dyn[o + r * 4 + c] = m[c * 4 + r]; };
  let frameGroup: GPUBindGroup | null = null;

  return {
    viewLayout, instances: { file, buffer: instBuf, names: used }, get count() { return n; },
    begin() { nd = 0; nj = 0; dynItems.length = 0; },
    add(d) {
      const m = lib.models.get(d.model); if (!m || nd >= MAX_DYN) return; const o = nd * 32;
      putMatrix(o, d.m); putMatrix(o + 12, d.prev); dyn.set(d.tint ?? [1, 1, 1], o + 24); dyn[o + 27] = 1; dyn.set(d.extra ?? [0, 0, 0, 0], o + 28);
      for (const prim of m.lods[Math.min(d.lod ?? 0, m.lods.length - 1)].prims) dynItems.push({ prim, at: nd, shadow: d.shadow !== false, skin: false }); nd++;
    },
    addSkinned(d) {
      const m = lib.models.get(d.model), k = d.joints.length / 4; if (!m || nj + k * 2 > MAX_JOINTS) return; jt.set(d.joints, nj * 4); jt.set(d.prev, (nj + k) * 4);
      for (const prim of m.lods[Math.min(d.lod, m.lods.length - 1)].prims) { if (nd >= MAX_DYN) break; const o = nd * 32; dyn.set(d.tints(prim.mat.name), o + 24); dyn[o + 27] = 1; dyn.set([d.flutter, nj, k, 0], o + 28); dynItems.push({ prim, at: nd, shadow: d.shadow !== false, skin: true }); nd++; }
      nj += k * 2;
    },
    setView(slot, m, opts) { const v = views[slot]; v.d.set(m); if (opts) v.d.set(opts, 16); write(g, v.b, 0, v.d); },
    viewGroup: slot => views[slot].group,
    prepare(enc, planes, cascades, active, eye, lodScale) {
      if (nd) write(g, dynBuf, 0, dyn, nd * 128); if (nj) write(g, jointBuf, 0, jt, nj * 16);
      cu.set(planes.subarray(0, 24)); cascades.forEach((c, i) => cu.set(c, 24 + i * 16)); cu.set([...eye, lodScale], 88); cu.set(active.map(a => (a ? 1 : 0)), 92); write(g, cub, 0, cu); write(g, counts, 0, zero);
      if (!n) return; const p = enc.beginComputePass({ label: 'cull' }); p.setPipeline(cullPass.pipeline); p.setBindGroup(0, cg); p.dispatchWorkgroups(Math.ceil(n / 64)); p.setPipeline(argPass.pipeline); p.setBindGroup(0, ag); p.dispatchWorkgroups(Math.ceil(draws.length / 256)); p.end();
    },
    draw(p) { drawDyn(p, false); recorded ??= record(frameGroup!); p.executeBundles([recorded[0]]); },
    drawShadow(p, c) { drawDyn(p, true); recorded ??= record(frameGroup!); p.executeBundles([recorded[c + 1]]); },
    drawGlass(p, pipes) {
      p.setVertexBuffer(0, lib.vertices()); p.setIndexBuffer(lib.indices(), 'uint32');
      for (const it of dynItems) if (it.prim.mat.glass) { p.setPipeline(it.skin ? pipes.skin : pipes.dyn); if (it.skin) p.setVertexBuffer(1, lib.skins()); p.setBindGroup(2, it.prim.mat.group); p.drawIndexed(it.prim.count, 1, it.prim.first, it.prim.base, it.at); }
      if (glass.length) p.setPipeline(pipes.inst); for (const it of glass) { p.setBindGroup(2, it.prim.mat.group); p.setVertexBuffer(1, list, it.at); p.drawIndexedIndirect(args, it.index * 20); }
    },
    setFrame(fg) { frameGroup = fg; recorded = null; },
  };
}
