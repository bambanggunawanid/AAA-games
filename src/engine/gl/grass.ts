/** Draws the grass of gl/meadow.ts, for WebGL. The table of plants and the lists exist three times and take turns: what the card may still be reading is never written to. */
import { U, bind, buffer, layout, shader, write } from '../gpu.ts';
import type { FrameContext, Layer, Shared } from '../engine.ts';
import { type Material, type Model, VERTEX_LAYOUT } from '../models.ts';
import { noisePixels } from '../surface.ts';
import { DEPTH } from '../wgsl/gbuffer.ts';
import { type Look, PARTS, PLANT, PLANTS, SIDE, createMeadow } from './meadow.ts';

/** What a tuft gets from the table instead of from its own piece of a vertex buffer. */
const GROWN = /* wgsl */`struct VG { @location(0) p: vec3f, @location(1) n: vec2f, @location(2) t: vec4f, @location(3) uv: vec2f, @location(4) c: vec4f, @location(5) id: u32 }
struct VI { p: vec3f, n: vec2f, t: vec4f, uv: vec2f, c: vec4f, at: vec4f, rot: vec2f, tint: vec4f, lean: vec2f }
@group(3) @binding(0) var<storage, read> plants: array<vec4f>;
@group(3) @binding(1) var<uniform> meadow: vec4f;           // reach of all grass
fn two(v: f32) -> vec2f { let k = u32(v); return vec2f(f32(k & 4095u), f32(k >> 12u)) / 2047.5 - 1.0; }
fn grown(v: VG) -> VI {
  let a = plants[v.id * 2u]; let b = plants[v.id * 2u + 1u]; let d = distance(a.xz, frame.cam.xz); let t = u32(b.y);
  let keep = select(1.0, 1.0 - smoothstep(b.w * 0.70, b.w * 0.98, d), b.w > 0.0) * (1.0 - smoothstep(meadow.x * 0.72, meadow.x, d));
  return VI(v.p, v.n, v.t, v.uv, v.c, vec4f(a.xyz, select(a.w * (0.35 + 0.65 * keep), 0.0, keep <= 0.02)), two(b.x), vec4f(vec3f(f32(t & 255u), f32((t >> 8u) & 255u), f32(t >> 16u)) / 255.0, keep), two(b.z));
}`;
function drawCode(draw: string): string {
  const c = draw.replace(/struct VI \{[^}]*\}/, GROWN).replace(/@vertex fn (vs|vs_s)\(i: VI\) -> (\w+) \{/g, '@vertex fn $1(v: VG) -> $2 { let i = grown(v);'); if (c.split('grown(v);').length !== 3) throw new Error('the shader of the grass has changed, see gl/grass.ts'); return c;
}

export function softGrass(s: Shared, draw: string, kinds: readonly Model[]): Layer {
  const { g, lib } = s, D = g.device, meadow = createMeadow({ near: s.land.near, road: s.land.road, control: s.maps!.control, light: s.maps!.light, noise: noisePixels() }), bytes = SIDE * SIDE * PLANT * 4;
  const own = layout(g, 'meadow', ['read', 'uniform'], 1), reach = buffer(g, 'meadow', 16, U.uniform), turns = Array.from({ length: 3 }, (_, i) => { const table = D.createBuffer({ label: `plants ${i}`, size: PLANTS * PLANT * 4, usage: U.storage | U.copyDst }); return { table, group: bind(g, own, [table, reach], 'meadow'), due: [] as number[], ids: null as GPUBuffer | null, room: 0 }; });
  const module = shader(g, 'grass', drawCode(draw)), id: GPUVertexBufferLayout = { arrayStride: 4, stepMode: 'instance', attributes: [{ shaderLocation: 5, offset: 0, format: 'uint32' }] }, make = (sh: boolean) => D.createRenderPipeline({
    label: sh ? 'grass shadow' : 'grass', layout: D.createPipelineLayout({ bindGroupLayouts: [sh ? s.frameLayout : s.surface.layout, s.viewLayout, lib.layout, own] }), ...(sh ? {} : s.surface.samples(true)), vertex: { module, entryPoint: sh ? 'vs_s' : 'vs', buffers: [VERTEX_LAYOUT, id] },
    fragment: sh ? { module, entryPoint: 'fs_s', targets: [] } : { module, entryPoint: 'fs', targets: s.surface.opaque }, primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: sh ? { format: 'depth32float', depthCompare: 'less', depthWriteEnabled: true, depthBias: 1, depthBiasSlopeScale: 1.2 } : { format: DEPTH, depthCompare: 'greater-equal', depthWriteEnabled: true },
  }), pipe = make(false), pipeS = make(true);
  interface Item { mat: Material; list: number; first: number; count: number }
  const items = (l: number, part: number): Item[] => kinds.flatMap((m, k) => m.lods[Math.min(l, m.lods.length - 1)].prims.map(p => ({ mat: p.mat, list: k * PARTS + part, first: p.first, count: p.count }))), seen = [...items(0, 0), ...items(1, 1), ...items(2, 2)], cast = [items(2, 3), items(2, 4)];
  const o: Look & { boxes: (Float32Array | null)[] } = { eye: [0, 0, 0], planes: new Float32Array(24), boxes: [null, null], spacing: 1, far: 0, lod0: 0, lod1: 0, cast: 0, sight: s.sight }, far = new Float32Array(4); let was: readonly number[] = [1e9, 0, 0], piece = -2, turn = 0, until = 0, had = [false, false]; const may = () => performance.now() < until;
  const paint = (p: GPURenderPassEncoder, list: readonly Item[]) => { const t = turns[turn]; if (!t.ids) return; let last: Material | null = null; p.setBindGroup(3, t.group); p.setVertexBuffer(0, lib.vertices()); p.setIndexBuffer(lib.indices(), 'uint32'); for (const it of list) { const n = meadow.count[it.list]; if (!n) continue; if (it.mat !== last) p.setBindGroup(2, (last = it.mat).group); p.setVertexBuffer(1, t.ids, meadow.start[it.list] * 4); p.drawIndexed(it.count, n, it.first); } };
  return {
    compute(_, c: FrameContext) {
      // the lists hold for two pictures, unless the second one is taken from somewhere else or draws a shadow box that the first one did not
      const n = c.quality, moved = Math.hypot(c.eye[0] - was[0], c.eye[1] - was[1], c.eye[2] - was[2]), fixed = n.name === 'fixed'; if (c.frame % 2 && moved < 3 && !(c.active[1] && !had[1]) && (!s.sight || s.sight.at === piece)) return; was = c.eye; piece = s.sight?.at ?? -1; had = [c.active[0], c.active[1]];
      o.eye = c.eye; o.planes = c.planes; o.boxes[0] = c.active[0] ? c.boxes[0] : null; o.boxes[1] = c.active[1] ? c.boxes[1] : null; o.spacing = 0.33 / Math.sqrt(Math.max(0.25, n.grass)); o.far = n.grassFar; o.lod0 = 7.5 * n.lod; o.lod1 = 24 * n.lod; o.cast = Math.min(24, n.splits[1]);
      until = performance.now() + (fixed ? 1e9 : moved > 25 ? 25 : meadow.missing ? 5 : 1.2); meadow.update(o, may);                                       // after a cut the picture is still dark, so there is time
      for (const t of turns) for (const x of meadow.fresh) t.due.push(x); meadow.fresh.length = 0; turn = (turn + 1) % 3; const t = turns[turn];
      for (const x of t.due) g.queue.writeBuffer(t.table, x * bytes, meadow.plants.buffer as ArrayBuffer, x * bytes, bytes); t.due.length = 0;
      const size = meadow.used * 4; if (size) { if (!t.ids || t.room < size) { t.ids?.destroy(); t.ids = buffer(g, `grass lists ${turn}`, t.room = Math.max(65536, size * 1.5 & ~3), U.vertex); } write(g, t.ids, 0, meadow.ids, size); }
      if (far[0] !== o.far) { far[0] = o.far; write(g, reach, 0, far); }
    },
    opaque(p) { p.setPipeline(pipe); paint(p, seen); }, shadow(p, cascade) { if (cascade > 1) return; p.setPipeline(pipeS); paint(p, cast[cascade]); },
  };
}
