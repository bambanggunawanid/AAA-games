/** Draws the grass of gl/meadow.ts, for WebGL. The table of plants and the lists exist three times and take turns: what the card may still be reading is never written to.
 *  All that has one picture is drawn with one call (gl/pieces.ts), and tiles that have been planted go over in a few rectangles. */
import { U, bind, buffer, layout, shader, write } from '../gpu.ts';
import type { FrameContext, Layer, Shared } from '../engine.ts';
import { type Material, type Model, cornersOf } from '../models.ts';
import { noisePixels } from '../surface.ts';
import { DEPTH } from '../wgsl/gbuffer.ts';
import { GRID, type Look, PARTS, PLANT, RINGS, SIDE, createMeadow } from './meadow.ts';
import { type Batch, MESHES, MOVED, batch, numbers, piece, release } from './pieces.ts';
import { TABLE_WIDTH } from './patch.ts';

/** The table of plants looks like the land: each of the four rings is a square of 16 x 16 tiles, a tile is 8 x 8 plants of two texels. Whoever rides on plants a row or a column of tiles, and that is one rectangle then. */
const WIDE = SIDE * PLANT / 4, ACROSS = GRID * WIDE, ROWS = RINGS / (TABLE_WIDTH / ACROSS) * GRID * SIDE;
/** Rectangles around these tiles (numbers as in gl/meadow.ts), as ring, column, row, columns, rows. Two become one where that takes no more than `spare` tiles besides, which costs less than another call; and a ring full of
 *  scattered tiles goes as a whole. */
export function blocks(tiles: readonly number[], spare = 12): number[][] {
  const out: number[][] = [], runs: number[][] = []; for (const t of [...new Set(tiles)].sort((a, b) => a - b)) { const r = Math.floor(t / (GRID * GRID)), x = t % GRID, y = Math.floor(t / GRID) % GRID, l = runs[runs.length - 1]; if (l && l[0] === r && l[2] === y && l[1] + l[3] === x) l[3]++; else runs.push([r, x, y, 1, 1]); }
  for (let r = 0; r < RINGS; r++) {
    const own: number[][] = []; for (const q of runs) if (q[0] === r) { const p = own.find(p => p[1] === q[1] && p[3] === q[3] && p[2] + p[4] === q[2]); if (p) p[4]++; else own.push(q); }
    for (const all = own.length > GRID;;) {
      let best = all ? 1e9 : spare + 1, a = 0, b = 0; for (let i = 0; i < (all ? 1 : own.length); i++) for (let j = i + 1; j < own.length; j++) { const p = own[i], q = own[j], w = Math.max(p[1] + p[3], q[1] + q[3]) - Math.min(p[1], q[1]), h = Math.max(p[2] + p[4], q[2] + q[4]) - Math.min(p[2], q[2]), more = w * h - p[3] * p[4] - q[3] * q[4]; if (more < best) { best = more; a = i; b = j; } }
      if (a === b) break; const p = own[a], [q] = own.splice(b, 1), x = Math.min(p[1], q[1]), y = Math.min(p[2], q[2]); p[3] = Math.max(p[1] + p[3], q[1] + q[3]) - x; p[4] = Math.max(p[2] + p[4], q[2] + q[4]) - y; p[1] = x; p[2] = y;
    } out.push(...own);
  } return out;
}

/** What a tuft gets from the table instead of from its own piece of a vertex buffer. */
const GROWN = /* wgsl */`struct VG { @location(0) p: vec3f, @location(1) n: vec2f, @location(2) t: vec4f, @location(3) uv: vec2f, @location(4) c: vec4f }
struct VI { p: vec3f, n: vec2f, t: vec4f, uv: vec2f, c: vec4f, at: vec4f, rot: vec2f, tint: vec4f, lean: vec2f }
@group(3) @binding(0) var<storage, read> plants: array<vec4f>;
@group(3) @binding(1) var<uniform> meadow: vec4f;           // reach of all grass
@group(3) @binding(2) var<storage, read> lists: array<u32>;
// where a plant is: ring, row and column of its tile, row and column in the tile
fn bed(id: u32) -> u32 { return ((id >> 14u) / ${TABLE_WIDTH / ACROSS}u * ${GRID * SIDE}u + ((id >> 10u) & 15u) * ${SIDE}u + ((id >> 3u) & 7u)) * ${TABLE_WIDTH}u + (id >> 14u) % ${TABLE_WIDTH / ACROSS}u * ${ACROSS}u + ((id >> 6u) & 15u) * ${WIDE}u + (id & 7u) * 2u; }
fn two(v: f32) -> vec2f { let k = u32(v); return vec2f(f32(k & 4095u), f32(k >> 12u)) / 2047.5 - 1.0; }
fn grown(v: VG, id: u32) -> VI {
  let at = bed(id); let a = plants[at]; let b = plants[at + 1u]; let d = distance(a.xz, frame.cam.xz); let t = u32(b.y);
  let keep = select(1.0, 1.0 - smoothstep(b.w * 0.70, b.w * 0.98, d), b.w > 0.0) * (1.0 - smoothstep(meadow.x * 0.72, meadow.x, d));
  return VI(v.p, v.n, v.t, v.uv, v.c, vec4f(a.xyz, select(a.w * (0.35 + 0.65 * keep), 0.0, keep <= 0.02)), two(b.x), vec4f(vec3f(f32(t & 255u), f32((t >> 8u) & 255u), f32(t >> 16u)) / 255.0, keep), two(b.z));
}`;
function drawCode(draw: string): string {
  const c = draw.replace(/struct VI \{[^}]*\}/, GROWN).replace(/@vertex fn (vs|vs_s)\(i: VI\) -> (\w+) \{/g, '@vertex fn $1(v: VG, @builtin(vertex_index) corner: u32, @builtin(instance_index) n: u32) -> $2 { let i = grown(v, standing(corner, n));'); if (c.split('grown(v, standing(').length !== 3) throw new Error('the shader of the grass has changed, see gl/grass.ts'); return c;
}

export function softGrass(s: Shared, draw: string, kinds: readonly Model[]): Layer {
  const { g, lib } = s, D = g.device, meadow = createMeadow({ near: s.land.near, road: s.land.road, control: s.maps!.control, light: s.maps!.light, noise: noisePixels() }), HEAD = MOVED + 3 * MESHES;
  const own = layout(g, 'meadow', ['read', 'uniform', 'read'], 1), reach = buffer(g, 'meadow', 16, U.uniform), group = (table: GPUBuffer, lists: GPUBuffer) => bind(g, own, [table, reach, lists], 'meadow'), turns = Array.from({ length: 3 }, (_, i) => { const table = D.createBuffer({ label: `plants ${i}`, size: ROWS * TABLE_WIDTH * 16, usage: U.storage | U.copyDst }), room = HEAD + 16384, lists = numbers(g, `grass lists ${i}`, room, false); return { table, lists, room, group: group(table, lists), due: [] as number[] }; });
  /** Tiles as they lie in the table, on their way there; and the lists. */ let bed = new Float32Array(4096), out = new Uint32Array(HEAD + 16384);
  const module = shader(g, 'grass', drawCode(draw)), make = (sh: boolean) => D.createRenderPipeline({
    label: sh ? 'grass shadow' : 'grass', layout: D.createPipelineLayout({ bindGroupLayouts: [sh ? s.frameLayout : s.surface.layout, s.viewLayout, lib.layout, own] }), ...(sh ? {} : s.surface.samples(true)), vertex: { module, entryPoint: sh ? 'vs_s' : 'vs', buffers: cornersOf(g, 'inst') },
    fragment: sh ? { module, entryPoint: 'fs_s', targets: [] } : { module, entryPoint: 'fs', targets: s.surface.opaque }, primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: sh ? { format: 'depth32float', depthCompare: 'less', depthWriteEnabled: true, depthBias: 1, depthBiasSlopeScale: 1.2 } : { format: DEPTH, depthCompare: 'greater-equal', depthWriteEnabled: true },
  }), pipe = make(false), pipeS = make(true);
  /** For the camera and the two shadow boxes: which lists each mesh takes, one behind the other, and what is drawn with one call. */
  interface Bed { mesh: number; lists: number[]; times: number } interface Pack extends Batch { mat: Material; items: { bed: Bed; first: number; count: number }[] }
  const view = (list: readonly (readonly [level: number, part: number])[]) => {
    const beds: Bed[] = [], packs: Pack[] = []; for (const [l, part] of list) kinds.forEach((m, k) => {
      const L = m.lods[Math.min(l, m.lods.length - 1)], mesh = L.prims[0].mesh!; let b = beds.find(x => x.mesh === mesh); if (b) { b.lists.push(k * PARTS + part); return; } beds.push(b = { mesh, lists: [k * PARTS + part], times: 0 });
      for (const p of L.prims) { let x = packs.find(q => q.mat.group === p.mat.group); if (!x) packs.push(x = { ...batch(), mat: p.mat, items: [] }); x.items.push({ bed: b, first: p.first, count: p.count }); }
    }); return { beds, packs };
  }, views = [view([[0, 0], [1, 1], [2, 2]]), view([[2, 3]]), view([[2, 4]])];
  const o: Look & { boxes: (Float32Array | null)[] } = { eye: [0, 0, 0], planes: new Float32Array(24), boxes: [null, null], spacing: 1, far: 0, lod0: 0, lod1: 0, cast: 0, sight: s.sight }, far = new Float32Array(4); let was: readonly number[] = [1e9, 0, 0], place = -2, turn = 0, until = 0, had = [false, false]; const may = () => performance.now() < until;
  const paint = (p: GPURenderPassEncoder, v: number) => { p.setBindGroup(3, turns[turn].group); p.setVertexBuffer(0, lib.vertices()); p.setIndexBuffer(lib.indices(), 'uint32'); for (const k of views[v].packs) { for (const { bed: b, first, count } of k.items) if (b.times) piece(k, count, first, b.times); if (!k.n) continue; p.setBindGroup(2, k.mat.group); release(p, k); } };
  /** Sends the tiles that this table does not have yet. */
  const sow = (table: GPUBuffer, due: number[]) => {
    for (const [r, x, y, w, h] of blocks(due)) {
      const line = w * WIDE * 4, size = line * h * SIDE; if (bed.length < size) bed = new Float32Array(size * 2);
      for (let j = 0; j < h; j++) for (let i = 0; i < w; i++) { const from = ((r * GRID + y + j) * GRID + x + i) * SIDE * SIDE * PLANT; for (let q = 0; q < SIDE; q++) { const a = from + q * SIDE * PLANT, b = (j * SIDE + q) * line + i * SIDE * PLANT; for (let k = 0; k < SIDE * PLANT; k++) bed[b + k] = meadow.plants[a + k]; } }
      g.gl!.inset(table, r % (TABLE_WIDTH / ACROSS) * ACROSS + x * WIDE, Math.floor(r / (TABLE_WIDTH / ACROSS)) * GRID * SIDE + y * SIDE, w * WIDE, h * SIDE, bed);
    } due.length = 0;
  };
  /** Puts the lists of every mesh one behind the other, and says where they begin. */
  const list = (t: typeof turns[number]) => {
    if (out.length < HEAD + meadow.used) out = new Uint32Array((HEAD + Math.ceil(meadow.used * 1.4) + 1023) & ~1023); const { ids, count, start } = meadow; let at = HEAD;
    for (let v = 0; v < 3; v++) for (const b of views[v].beds) { const from = at; for (const l of b.lists) for (let i = start[l], end = i + count[l]; i < end; i++) out[at++] = ids[i]; b.times = at - from; out[MOVED + v * MESHES + b.mesh] = from; }
    if (t.room < out.length) { t.lists.destroy(); t.lists = numbers(g, `grass lists ${turn}`, t.room = out.length, false); t.group = group(t.table, t.lists); } g.queue.writeBuffer(t.lists, MOVED * 4, out.buffer, MOVED * 4, (((at + 1023) & ~1023) - MOVED) * 4);
  };
  return {
    compute(_, c: FrameContext) {
      // the lists hold for two pictures, unless the second one is taken from somewhere else or draws a shadow box that the first one did not
      const n = c.quality, spacing = 0.33 / Math.sqrt(Math.max(0.25, n.grass)), anew = spacing !== o.spacing, moved = Math.hypot(c.eye[0] - was[0], c.eye[1] - was[1], c.eye[2] - was[2]), fixed = n.name === 'fixed'; if (c.frame % 2 && moved < 3 && !anew && !(c.active[1] && !had[1]) && (!s.sight || s.sight.at === place)) return; was = c.eye; place = s.sight?.at ?? -1; had = [c.active[0], c.active[1]];
      o.eye = c.eye; o.planes = c.planes; o.boxes[0] = c.active[0] ? c.boxes[0] : null; o.boxes[1] = c.active[1] ? c.boxes[1] : null; o.spacing = spacing; o.far = n.grassFar; o.lod0 = 7.5 * n.lod; o.lod1 = 24 * n.lod; o.cast = Math.min(24, n.splits[1]);
      until = performance.now() + (fixed ? 1e9 : moved > 25 || anew ? 25 : meadow.missing ? 2 : 1.2); meadow.update(o, may);                                       // after a cut the picture is still dark, so there is time
      for (const t of turns) for (const x of meadow.fresh) t.due.push(x); meadow.fresh.length = 0; turn = (turn + 1) % 3; const t = turns[turn];
      sow(t.table, t.due); list(t);
      if (far[0] !== o.far) { far[0] = o.far; write(g, reach, 0, far); }
    },
    opaque(p) { p.setPipeline(pipe); paint(p, 0); }, shadow(p, cascade) { if (cascade > 1) return; p.setPipeline(pipeS); paint(p, cascade + 1); },
  };
}
