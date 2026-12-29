/** Placed objects (GPU culled, detail levels, indirect draws) and moving objects (cars, boards, riders, gulls). */
import { type Gpu, type Slot, U, bind, buffer, computePass, layout, shader, write } from './gpu.ts';
import type { Files } from './files.ts';
import { type Library, type Material, type Model, cornersOf } from './models.ts';
import { ARGS, CULL, OBJECTS } from './wgsl/objects.ts';
import { DEPTH } from './wgsl/gbuffer.ts';
import type { Surface } from './surface.ts';
import { MAX_SPOTS } from './wgsl/common.ts';
import { type Mat4, type V3, quat, rng } from './math.ts';
import { LISTS, cullInPieces } from './gl/cull.ts';
import { createDraws } from './gl/draws.ts';
import type { Chores } from './chores.ts';
import type { Sight } from './sight.ts';
import { standsOn, stays } from './shade.ts';
import { ladder, levelAt } from './levels.ts';

export const VIEW_SLOTS: Slot[] = ['uniform', 'read', 'read', 'read'];
export const CASCADES = 4;
const MAX_DYN = 512, MAX_JOINTS = 24 * 64 * 2 * 3;

export interface InstanceFile { types: string[]; count: number; pos: number[]; quat: number[]; scale: number[]; type: number[]; tint: number[] }

/** Distances (metres, at scale 1 and a 60 degree lens) where detail levels end, last = gone; and how far a shadow stretches the culling sphere. */
export const RANGES: [RegExp, number[], number][] = [
  [/^(oak|cypress|pine|euca|palm)/, [24, 62, 150, 9000], 1.1], [/^fan_/, [13, 42, 230], 1.05], [/^(barrier|picket|stone_wall|wood_gate)/, [18, 60, 420], 1.05], [/^(flag|bunting|podium|tent|speakers|bleachers|bus_stop|fruit|billboard|lamp_post|lantern|string|mail_row|road_work|telescope|campfire)/, [26, 90, 900], 1.05],
  [/^(farmhouse|ranch|barn|cabin|gas_station|diner|greenhouse|water_tower|windpump)/, [48, 170, 5000], 1.05], [/^(lighthouse|radio_mast|turbine|sail|fishing_boat)/, [90, 400, 16000], 1.05], [/^(cow|horse|deer|seal|pelican|dog)/, [20, 70, 700], 1.05],
  [/^(pampas|ceanothus|manzanita|reeds|fern|log_|stump|driftwood|rock_mossy)/, [9, 30, 380], 1.1], [/^(iceplant|weed|branch|leaf_litter)/, [6, 20, 95], 1], [/^(shrub|agave)/, [9, 30, 520], 1.1], [/^cliff/, [22, 75, 2600], 1.1], [/^outcrop/, [18, 60, 2200], 1.1], [/^seastack/, [160, 600, 12000], 1.05],
  [/^rock/, [7, 26, 420], 1.1], [/^pebbles/, [5, 16, 70], 1], [/^pole/, [22, 1600], 1], [/^(sign|chevron|delineator|cone|mailbox|trash|boulder)/, [16, 420], 1], [/^(guardrail|fence)/, [16, 700], 1],
  [/^bridge/, [260, 9000], 1.1], [/^(wagon|van|pickup)/, [16, 55, 900], 1.05], [/.*/, [40, 160, 2500], 1.05],
];

/** People are looked at more closely, and cars with their smooth sides most of all. One rides through arches and over bridges. */
const PEOPLE = 1.3, CARS = 2, CAR = /^(wagon|van|pickup)$/, THROUGH = /^(arch|bridge|bunting|string)/;
/** The levels of a standing thing in the light way and where each of them ends; `r` are its RANGES. */
export function levelsOf(name: string, m: { miss?: readonly number[]; lods: readonly { tris: number }[]; min: ArrayLike<number>; max: ArrayLike<number> }, r: readonly number[]): { take: number[]; ends: number[] } {
  const gone = r[r.length - 1]; if (m.miss) return ladder(m.lods.map((l, i) => ({ tris: l.tris, miss: m.miss![i] * (CAR.test(name) ? CARS : 1) })), gone, Math.max(m.max[0] - m.min[0], m.max[2] - m.min[2]) / 2, THROUGH.test(name));
  const take = m.lods.map((_, l) => l).slice(0, 4); return { take, ends: take.map((l, i) => (i + 1 < take.length ? r[Math.min(l, r.length - 2)] : gone)) };
}

/** One list out of several. */
export function joinInstances(list: readonly InstanceFile[]): InstanceFile {
  const types: string[] = [], all = (k: 'pos' | 'quat' | 'scale' | 'tint') => ([] as number[]).concat(...list.map(f => f[k]));
  const type = list.map(f => { const at = f.types.map(t => { const k = types.indexOf(t); return k >= 0 ? k : types.push(t) - 1; }); return f.type.map(t => at[t]); });
  return { types, count: list.reduce((n, f) => n + f.count, 0), pos: all('pos'), quat: all('quat'), scale: all('scale'), type: ([] as number[]).concat(...type), tint: all('tint') };
}

export interface DynDraw { model: string; m: Mat4; prev: Mat4; tint?: number[]; extra?: number[]; lod?: number; shadow?: boolean; /** A hill stands before it: only its shadow may be seen. */ hidden?: boolean }
export interface SkinDraw { model: string; joints: Float32Array; prev: Float32Array; tints: (name: string) => number[]; flutter: number; lod: number; center: V3; shadow?: boolean; hidden?: boolean; /** The own rider: always in the middle of the picture, so he never changes his level. */ hold?: boolean }

export interface Scene {
  viewLayout: GPUBindGroupLayout;
  instances: { file: InstanceFile; buffer: GPUBuffer; names: string[] };
  /** Objects that move or change this frame. Call before `prepare`. `eye`: where the lens will be, for the levels of the light way. */
  begin(eye?: V3): void; add(d: DynDraw): void; addSkinned(d: SkinDraw): void;
  prepare(enc: GPUCommandEncoder, planes: Float32Array, cascades: Mat4[], active: boolean[], eye: V3, lodScale: number, density?: number, ahead?: V3): void;
  /** For tests: what the GPU wanted to draw although the survey had left it out, triangles per view, and how many draws there would be without the survey. */
  check(): Promise<{ missing: string[]; tris: number[]; all: number; /** Draw calls of the survey by model, camera and shadows apart. */ by: Map<string, [number, number]> }>;
  /** Draw calls for things that stand still, all views together. */
  readonly calls: number;
  setView(slot: number, m: Mat4, opts?: number[]): void;
  /** With baked shadows: whoever throws one that no file knows, as spheres; those that move, and light things that somebody could carry away. */ casters(): readonly { c: V3; r: number }[];
  /** With baked shadows: height of the ground below a place, and how far a shadow grows along the ground with every metre of height. */ footing: ((x: number, y: number, z: number) => readonly [number, number]) | null;
  viewGroup(slot: number): GPUBindGroup;
  draw(p: GPURenderPassEncoder): void;
  drawShadow(p: GPURenderPassEncoder, cascade: number): void;
  /** Shadows of a lamp: moving things inside `planes`, and what stands near the camera (everything the second shadow box holds). `spots` tells beforehand how many lamps there may be. */
  drawSpot(p: GPURenderPassEncoder, spot: number, planes: Float32Array): void; spots(n: number): void;
  /** Transparent parts (glass), for the forward pass, with a pipeline the caller made from `glassVertex`. */
  drawGlass(p: GPURenderPassEncoder, pipes: { inst: GPURenderPipeline; dyn: GPURenderPipeline; skin: GPURenderPipeline }): void;
  /** Group 0 for the recorded draws, shadows and pictures; call when one of them is made anew. */
  setFrame(group: GPUBindGroup, lit?: GPUBindGroup): void;
  readonly count: number;
  /** Replaces everything that stands still, a little at a time while the game goes on; the picture changes at the very end. What is hidden stays hidden. */
  fill(file: InstanceFile, chores?: Pick<Chores, 'turn' | 'over'>): Promise<void>;
  /** Compiles what may be needed later. */
  warm(): Promise<void>;
  /** Takes one standing thing out of the picture or puts it back; `index` counts through the whole list. */
  hide(index: number, away: boolean): void;
  /** Triangles the last frame drew for the camera and the four shadow maps, by model. For tuning only. */
  tally(): Promise<{ view: number; model: string; lod: number; n: number; tris: number }[]>;
}

export async function loadInstances(files: Files): Promise<InstanceFile> { return files.json<InstanceFile>('world/instances.json'); }

/** Parked cars stand on wheels too: four more objects for each of them, at its hubs. `of`: whose wheel each of these is. */
export function* onWheels(f: InstanceFile, lib: Library): Generator<void, InstanceFile & { of: number[] }> {
  const out = { of: [] as number[], types: f.types.slice(), count: f.count, pos: [] as number[], quat: [] as number[], scale: [] as number[], type: [] as number[], tint: [] as number[] };
  const hubs = f.types.map(n => ['wheel_fl', 'wheel_fr', 'wheel_rl', 'wheel_rr'].map(w => `${n}/${w}`).filter(w => lib.models.has(w)));
  for (let i = 0; i < f.count; i++) if (hubs[f.type[i]].length) for (const name of hubs[f.type[i]]) {
    const m = lib.models.get(name)!; let t = out.types.indexOf(name); if (t < 0) t = out.types.push(name) - 1;
    const q = f.quat.slice(i * 4, i * 4 + 4), at = quat.rot(quat.norm(q), m.pivot); out.count++; out.of.push(i); out.type.push(t); out.quat.push(...q); out.scale.push(f.scale[i]); out.tint.push(0xffffff); for (let a = 0; a < 3; a++) out.pos.push(f.pos[i * 3 + a] + at[a] * f.scale[i] / 10);
  }
  for (const k of ['pos', 'quat', 'scale', 'type', 'tint'] as const) { yield; out[k] = f[k].concat(out[k]); } return out;
}

/** Sorts the members of a kind into squares of 80 m. */
export function squares(own: number[], f: Float32Array, size: number): { members: Uint32Array; cells: Float32Array } {
  const by = new Map<number, number[]>(); for (const i of own) { const key = Math.floor(f[i * 12] / 80 + 512) * 1024 + Math.floor(f[i * 12 + 2] / 80 + 512), a = by.get(key); if (a) a.push(i); else by.set(key, [i]); }
  const members = new Uint32Array(own.length), cells = new Float32Array(by.size * 8); let n = 0, c = 0;
  for (const list of by.values()) {
    const lo = [1e9, 1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9, -1e9], start = n; for (const i of list) { members[n++] = i; for (let a = 0; a < 4; a++) { const v = f[i * 12 + a]; if (v < lo[a]) lo[a] = v; if (v > hi[a]) hi[a] = v; } }
    cells.set([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2, Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2 + size * hi[3], Math.max(lo[3], 1e-3), Math.max(hi[3], 1e-3), start, n], c++ * 8);
  }
  return { members, cells };
}

export function createScene(g: Gpu, lib: Library, file: InstanceFile, frameLayout: GPUBindGroupLayout, shadowFormat: GPUTextureFormat, look_: Surface, /** Things that can be run into, by their place in the list. */ firm: ReadonlySet<number> = new Set(), /** Which things the camera can see at all (sight.ts), counted through all lists as `placed` in engine.ts has them. */ sight: Sight | null = null): Scene {
  /** No compute (WebGL): JavaScript chooses with the same rules (gl/cull.ts), and draws all of it in a few calls (gl/draws.ts). */
  const soft = !!g.gl, cullPass = soft ? null! : computePass(g, 'cull', CULL, ['uniform', 'read', 'read', 'read', 'write', 'write', 'read']), argPass = soft ? null! : computePass(g, 'args', ARGS, ['read', 'read', 'write']), cu = new Float32Array(24 + 64 + 12), cub = soft ? null! : buffer(g, 'cull', cu.byteLength, U.uniform);
  interface Item { slot: number; prim: Model['lods'][0]['prims'][0]; at: number; index: number; /** Its list in gl/cull.ts. */ list: number }
  /** What the survey needs to know about a kind of thing: who they are, how far they are seen, and which draws belong to each view and level. */
  interface Fact { /** For each square: whether anything in it can be seen from this piece of road or from the next one. */ open: Uint8Array; members: Uint32Array; /** Squares of 80 m that hold some of them: middle, radius, smallest and largest scale, first and last member. */ cells: Float32Array; reach: number; off: number; lod: number[]; levels: number; casts: boolean; stretch: number; groups: Map<number, Item[]>; bits: number; all: number; center: V3; radius: number; small: boolean }
  /** Lays out everything that stands still. Done once more when the rest of the land has been loaded, while the game goes on: `yield` marks where it can pause. */
  function* place(file: InstanceFile) {
  const given = file.count, all_ = yield* onWheels(file, lib), { of } = all_; file = all_;
  yield; const used = [...new Set(file.type)].map(t => file.types[t]).filter(n => lib.models.has(n)), index = new Map(used.map((n, i) => [n, i])), models = used.map(n => lib.models.get(n)!), kindOf = file.types.map(n => index.get(n) ?? -1);
  yield; const keep: number[] = []; for (let i = 0; i < file.count; i++) if (kindOf[file.type[i]] >= 0) keep.push(i);
  yield;
  const n = keep.length, data = new ArrayBuffer(Math.max(1, n) * 48), f = new Float32Array(data), u = new Uint32Array(data), per = new Uint32Array(Math.max(1, used.length)), rnd = rng(11), sways = used.map(n => (/^(oak|cypress|shrub|agave|pine|euca|palm|pampas|ceanothus|manzanita|fern|reeds|weed|bunting|flag)/.test(n) ? 1 : 0)), own: number[][] = used.map(() => []);
  for (let k = 0; k < n; k++) {
    if (k % 500 === 499) yield; const i = keep[k], o = k * 12, t = kindOf[file.type[i]]; per[t]++; own[t].push(k);
    f[o] = file.pos[i * 3] / 100; f[o + 1] = file.pos[i * 3 + 1] / 100; f[o + 2] = file.pos[i * 3 + 2] / 100; f[o + 3] = file.scale[i] / 1000;
    const q = quat.norm([file.quat[i * 4], file.quat[i * 4 + 1], file.quat[i * 4 + 2], file.quat[i * 4 + 3]]); f.set(q, o + 4); if (soft) { f[o + 8] = file.tint[i] ?? 0xffffff; f[o + 9] = t; } else { u[o + 8] = file.tint[i] ?? 0xffffff; u[o + 9] = t; } const r = rnd(); f[o + 10] = firm.has(i) ? r * 0.34 : r; f[o + 11] = sways[t];           // the seed also decides who is left out where few small things are drawn (Quality.density)
  }
  yield; const instBuf = g.device.createBuffer({ label: 'instances', size: data.byteLength, usage: U.storage | U.copyDst }); for (let at = 0; at < data.byteLength; at += 1 << 18) { write(g, instBuf, at, new Uint8Array(data, at, Math.min(1 << 18, data.byteLength - at))); yield; }          // two megabytes, a little at a time
  // the number of each thing in the table of what can be seen: a wheel is seen with its car. Up to `same` it is its own number
  const table = Uint32Array.from(keep, i => (i < given ? i : of[i - given])), clear = new Uint32Array(Math.max(1, n + 31 >> 5)).fill(0xffffffff); let same = 0; while (same < n && table[same] === same) same++; same &= ~31;

  // lists: kind x (camera + cascades) x lod
  const kinds = new ArrayBuffer(Math.max(1, used.length) * 48), kf = new Float32Array(kinds), ku = new Uint32Array(kinds), slots = Math.max(1, used.length) * 20, base = new Uint32Array(slots); let total = 0;
  const items: Item[][] = [[], [], [], [], []], draws: number[] = [], glass: Item[] = [], facts: Fact[] = [];
  for (let k = 0; k < used.length; k++) {
    yield; const name = used[k], m = models[k], [, r, sh] = RANGES.find(([re]) => re.test(name))!, few1 = look_.lite ? levelsOf(name, m, r) : null, L = few1 ? few1.take.length : Math.min(4, m.lods.length), lod = [1e9, 1e9, 1e9, r[r.length - 1]]; for (let i = 0; i < L - 1; i++) lod[i] = few1 ? few1.ends[i] : r[Math.min(i, r.length - 2)]; const levels = few1 ? few1.take.map(l => m.lods[l]) : m.lods;
    const small = m.radius < 1 && /^(rock|pebbles)/.test(name), flat = (small && name === 'pebbles_a') || (look_.lite && /^(weed|leaf_litter|branch_litter|iceplant|pebbles)/.test(name)) || (look_.baked && stays(name)), groups = new Map<number, Item[]>(), few = /^(shrub|pebbles|rock_[a-f]$|agave|pampas|iceplant|ceanothus|manzanita|fern|reeds|weed|branch|leaf|driftwood|fan_)/.test(name); let all = 0;
    kf.set([...m.center, m.radius, ...lod], k * 12); ku[k * 12 + 8] = L; ku[k * 12 + 9] = (flat ? 0 : 1) | (few ? 2 : 0); kf[k * 12 + 10] = sh;
    for (let v = 0; v < 5; v++) for (let l = 0; l < 4; l++) {
      const s = k * 20 + v * 4 + l; base[s] = total; if (l >= L) continue; total += per[k];
      for (const prim of v ? (look_.baked && flat ? [] : levels[l].casts) : levels[l].prims) { const it = { slot: s, prim, at: base[s] * 4, index: draws.length / 4, list: k * LISTS + v * 4 + l }; if (prim.mat.glass) glass.push(it); else { items[v].push(it); const key = s % 20 + 20 * prim.mat.order, at = groups.get(key); if (at) at.push(it); else groups.set(key, [it]); } draws.push(prim.count, prim.first, prim.base, s); }
      if (!v || !flat) all |= 1 << (v * 4 + l);
    }
    const plots = squares(own[k], f, m.radius + Math.hypot(m.center[0], m.center[1], m.center[2]));
    facts.push({ ...plots, open: new Uint8Array(plots.cells.length / 8).fill(1), reach: m.radius, off: Math.hypot(m.center[0], m.center[1], m.center[2]), lod, levels: L, casts: !flat, stretch: sh, groups, bits: 0, all, center: m.center, radius: m.radius, small: few });
  }
  const loose: { c: V3; r: number }[] = []; if (look_.baked) for (const [k, F] of facts.entries()) if (F.casts) for (const i of F.members) loose.push({ c: [f[i * 12], f[i * 12 + 1] + F.center[1], f[i * 12 + 2]], r: models[k].radius });
  yield; const slot = new Int32Array(file.count).fill(-1); for (let k = 0; k < n; k++) slot[keep[k]] = k; yield;
  const facts_ = { file, used, n, instBuf, items, facts, glass, table, clear, same, wide: soft ? null! : clear.slice(), told: -1, loose, fresh: true, slot, sizes: f, draws: draws.length / 4 };
  yield; if (soft) return { ...facts_, cull: yield* cullInPieces(facts, f, n), order: items.slice(0, 3), gone: [instBuf], list: null!, counts: null!, args: null!, zero: null!, cg: null!, ag: null!, clearBuf: null! };
  const list = buffer(g, 'visible', Math.max(4, total * 4), U.storage | U.vertex), counts = buffer(g, 'counts', slots * 4, U.storage), args = buffer(g, 'args', Math.max(20, draws.length / 4 * 20), U.storage | U.indirect | U.copySrc), zero = new Uint32Array(slots);
  const clearBuf = buffer(g, 'in sight', clear, U.storage), cg = cullPass.bind([cub, instBuf, buffer(g, 'kinds', new Uint8Array(kinds), U.storage), buffer(g, 'bases', base, U.storage), counts, list, clearBuf]), ag = argPass.bind([buffer(g, 'draws', new Uint32Array(draws.length ? draws : [0, 0, 0, 0]), U.storage), counts, args]);
  return { ...facts_, cull: null!, order: null!, list, counts, args, zero, cg, ag, clearBuf, gone: [instBuf, list, counts, args, clearBuf] };
  }
  type Placed = ReturnType<typeof place> extends Generator<unknown, infer R> ? R : never;
  const atOnce = (it: ReturnType<typeof place>): Placed => { for (;;) { const r = it.next(); if (r.done) return r.value; } };
  let S = atOnce(place(file)); const hidden = new Set<number>();

  /** The table of what can be seen (sight.ts) in the numbers of this list. */
  const mine = (bits: Uint32Array | null, out: Uint32Array): Uint32Array => { if (!bits) return out.fill(0xffffffff); const { table, same } = S; out.fill(0, same >> 5).set(bits.subarray(0, same >> 5)); for (let k = same; k < S.n; k++) { const i = table[k]; if (bits[i >> 5] >>> (i & 31) & 1) out[k >> 5] |= 1 << (k & 31); } return out; };
  /** Only when the lens has come to another piece of road there is something to tell to whoever chooses. The survey (below) works on for some pictures with what it found, so it also knows what the next piece shows. */
  let piece = -2; const tell = () => {
    if (!sight || S.told === sight.version) return; if (S.told < 0 || Math.abs(sight.at - piece) !== 1) S.fresh = true; S.told = sight.version; piece = sight.at; mine(sight.things, S.clear); if (soft) return S.cull.see(S.clear);
    write(g, S.clearBuf, 0, S.clear); const w = mine(sight.around, S.wide); for (const { open, cells: C, members } of S.facts) for (let c = 0; c < open.length; c++) { open[c] = 0; for (let j = C[c * 8 + 6], e = C[c * 8 + 7]; j < e; j++) if (w[members[j] >> 5] >>> (members[j] & 31) & 1) { open[c] = 1; break; } }
  };

  // moving things. WebGL never asks where they were a picture ago, so there it is not sent either: five fours a row instead of eight
  const ROW = soft ? 20 : 32, TINT = soft ? 12 : 24, WHITE = [1, 1, 1], NONE = [0, 0, 0, 0], dyn = new Float32Array(MAX_DYN * 32), dynBuf = buffer(g, 'moving', dyn.byteLength, U.storage), jt = new Float32Array(MAX_JOINTS * 4), jointBuf = buffer(g, 'joints', jt.byteLength, U.storage);
  let nd = 0, nj = 0; const dynItems: { prim: Item['prim']; at: number; /** For shadows, or for the eye. */ cast: boolean; skin: boolean; c: V3; r: number }[] = [], look = new Float32Array(24), /** Middle of what is being added. The next one uses it again: whoever keeps it needs a copy. */ mid: V3 = [0, 0, 0];
  /** Of something that moves: the level asked for, or, where the light way knows better, the coarsest one that shows no difference at this distance. */
  let lens: V3 = [0, 0, 0], fine = 0.47; const levelOf = (m: Model, lod: number, c: V3, keen = 1): number => (m.miss ? levelAt(m.miss, 0, Math.hypot(c[0] - lens[0], c[1] - lens[1], c[2] - lens[2]) / (fine * keen)) : Math.min(lod, m.lods.length - 1));
  /** One that moves: the level that the eye sees and the one that throws the shadow (null: none), its row or, with bones, the first of its rows, and a sphere around it. */
  const put = (shown: Model['lods'][0] | null, casts: Model['lods'][0] | null, at: number, skin: boolean, c: V3, r: number): void => {
    if (draws) { draws.add(shown, casts, at, skin, c, r); return; } const own: V3 = [c[0], c[1], c[2]]; if (casts) for (const prim of casts.casts) dynItems.push({ prim, at, cast: true, skin, c: own, r }); if (shown) for (const [i, prim] of shown.prims.entries()) dynItems.push({ prim, at: skin ? at + (prim.part ?? i) : at, cast: false, skin, c: own, r });
  };
  /** With WebGL everything is drawn in a few calls (gl/draws.ts): the camera and two shadow boxes. */
  const draws = soft ? createDraws(g, lib, 3, MAX_DYN, (kind, m, shadow) => pipe(kind, m, shadow)) : null, settle = () => draws?.settle(S.order, S.glass); settle();
  const viewLayout = layout(g, 'view', VIEW_SLOTS, 1 | 2), groupOf = (b: GPUBuffer, i: number) => bind(g, viewLayout, [b, S.instBuf, dynBuf, jointBuf, ...(draws ? [lib.pages!, draws.table] : [])], `view ${i}`), views = Array.from({ length: CASCADES + 1 + (look_.lite ? 0 : MAX_SPOTS) }, (_, i) => { const b = buffer(g, `view ${i}`, 80, U.uniform), d = new Float32Array(20); if (soft) d[17] = i; return { b, d, group: groupOf(b, i) }; }), regroup = () => views.forEach((v, i) => { v.group = groupOf(v.b, i); });

  // a lamp has nothing to flatten: what is behind it throws no shadow
  const module = shader(g, 'objects', look_.lite ? OBJECTS : OBJECTS.replace('c.z = max(c.z, 0.0);', 'if (view.opts.x == 0.0) { c.z = max(c.z, 0.0); }')), [pl, plLit] = [frameLayout, look_.layout].map(l => g.device.createPipelineLayout({ bindGroupLayouts: [l, viewLayout, lib.layout] })), cache = new Map<string, GPURenderPipeline>();
  const quick = new WeakMap<Material, GPURenderPipeline[]>(), pipe = (kind: 'inst' | 'dyn' | 'skin', m: Material, shadow: boolean) => {
    let own = quick.get(m); if (!own) quick.set(m, own = []); const i = (kind === 'inst' ? 0 : kind === 'dyn' ? 2 : 4) + (shadow ? 1 : 0); if (own[i]) return own[i];
    const key = named(kind, m, shadow); let p = cache.get(key); if (!p) cache.set(key, p = g.device.createRenderPipeline(recipe(kind, m, shadow))); return own[i] = p;
  };
  type Look = Pick<Material, 'cutout' | 'twoSided' | 'rock'>; const named = (kind: string, m: Look, shadow: boolean) => `${kind}${shadow ? 's' : 'g'}${m.cutout ? 'c' : ''}${m.twoSided && !shadow ? '2' : ''}${m.rock && !shadow ? 'r' : ''}`;
  const recipe = (kind: 'inst' | 'dyn' | 'skin', m: Look, shadow: boolean): GPURenderPipelineDescriptor => {
    const key = named(kind, m, shadow); return {
      label: `objects ${key}`, layout: shadow ? pl : plLit, ...(shadow ? {} : look_.samples(soft && (m.cutout || kind === 'inst'))), vertex: { module, entryPoint: `vs_${kind}${shadow ? '_s' : ''}`, buffers: cornersOf(g, kind) },
      fragment: shadow ? (m.cutout ? { module, entryPoint: 'fs_s', targets: [] } : undefined) : { module, entryPoint: 'fs', targets: look_.opaque, constants: { CUT: m.cutout ? 1 : 0, ROCK: m.rock ? 1 : 0, ...(soft ? { FADE: kind === 'inst' ? 1 : 0 } : {}) } },
      primitive: { topology: 'triangle-list', cullMode: m.twoSided || shadow ? 'none' : 'back' },
      depthStencil: shadow ? { format: shadowFormat, depthCompare: 'less', depthWriteEnabled: true, depthBias: 1, depthBiasSlopeScale: 1.5 } : { format: DEPTH, depthCompare: 'greater-equal', depthWriteEnabled: true },
    };
  };
  /** Every kind of surface there can be, compiled beside the running pictures, so that the first car, rider or rock of its kind does not hold up the ride. */
  const warm = async (): Promise<void> => {
    const all: Promise<void>[] = []; for (const kind of ['inst', 'dyn', 'skin'] as const) for (const shadow of [false, true]) for (const cutout of [false, true]) for (const twoSided of shadow ? [false] : [false, true]) for (const rock of shadow || kind !== 'inst' ? [false] : [false, true]) {
      const m = { cutout, twoSided, rock }, key = named(kind, m, shadow); if (cache.has(key)) continue; const one = g.device.createRenderPipelineAsync(recipe(kind, m, shadow)).then(p => { if (!cache.has(key)) cache.set(key, p); }, () => { /* it is compiled when it is needed, and says then what is wrong */ });
      if (soft) all.push(one); else await one;                                                            // over WebGL the loading screen waits for all of them, else they come one by one beside the running pictures
    } await Promise.all(all);
  };
  /** The GPU decides about every single thing that stands still, but asking it about hundreds of empty draws costs time, most of all on tablets.
   *  So a rolling survey finds out which kinds can show up at which level in which view at all, a few kinds each frame, with room for what
   *  the camera does until their next turn. Their draw calls are recorded once, one bundle for each kind, view and level. */
  const bundles = new Map<number, GPURenderBundle>(), wanted: GPURenderBundle[][] = [[], [], [], [], []]; let recordedAt = -1, stale = true, turnAt = 0, from: V3 = [1e9, 0, 0], facing: V3 = [0, 0, 1], zoom = 1, calls = 0, lampViews = 0; const wantedSpot: GPURenderBundle[][] = Array.from({ length: MAX_SPOTS }, () => []), SPOT = 0x100000;
  const forget = () => { bundles.clear(); stale = true; ahead_ = 0; };
  /** Records a few of the draws nobody has asked for yet, picture by picture, so that a bend that shows much that is new costs no more than any other. */
  let ahead_ = 0; const record = () => { let n = 0; for (; ahead_ < S.facts.length && n < 4; ahead_++) for (const [key, its] of S.facts[ahead_].groups) {
    if ((!look_.lite || key % 20 < 12) && !bundles.has(ahead_ * 64 + key)) { bundle(ahead_, key, its); n++; }
    if (Math.floor(key % 20 / 4) === 2) for (let i = 0; i < lampViews; i++) if (!bundles.has(ahead_ * 64 + key + (i + 1) * SPOT)) { bundle(ahead_, key, its, i); n++; }
  } };
  const bundle = (k: number, key: number, its: Item[], spot = -1): GPURenderBundle => {
    const id = k * 64 + key + (spot + 1) * SPOT; let done = bundles.get(id); if (done) return done; const v = Math.floor(key % 20 / 4);
    const b = g.device.createRenderBundleEncoder(v ? { colorFormats: [], depthStencilFormat: shadowFormat } : { colorFormats: look_.formats, depthStencilFormat: DEPTH, sampleCount: look_.samples().multisample?.count });
    b.setBindGroup(0, v ? frameGroup! : litGroup!); b.setBindGroup(1, views[spot < 0 ? v : CASCADES + 1 + spot].group); b.setVertexBuffer(0, lib.vertices()); b.setIndexBuffer(lib.indices(), 'uint32'); let lastP: GPURenderPipeline | null = null;
    for (const it of its) { const p = pipe('inst', it.prim.mat, v > 0); if (p !== lastP) { b.setPipeline(p); lastP = p; } b.setBindGroup(2, it.prim.mat.group); b.setVertexBuffer(1, S.list, it.at); b.drawIndexedIndirect(S.args, it.index * 20); }
    done = b.finish({ label: its[0].prim.mat.cutout ? 'objects instgc' : 'objects instg' });                    // asked for by without.ts
    bundles.set(id, done); return done;
  };
  const ROOM = 9, TURN = 0.3, sizes = new Float32Array(5);
  /** Which levels lie between two distances. */
  const between = (F: Fact, near: number, far: number): number => { let bits = 0; for (let l = 0; l < F.levels; l++) if (far >= (l ? 0.9 * F.lod[l - 1] : 0) && near <= (l + 1 < F.levels ? F.lod[l] : F.lod[3])) bits |= 1 << l; return bits; };
  /** Which shadow boxes a sphere of radius r can throw a shadow into. */
  const boxed = (boxes: Float32Array[], x: number, y: number, z: number, r: number): number => {
    let hit = 0; for (let c = 0; c < boxes.length; c++) { const m = boxes[c], w = sizes[c], room = 1.45 + r * w; if (Math.abs(m[0] * x + m[4] * y + m[8] * z + m[12]) <= room && Math.abs(m[1] * x + m[5] * y + m[9] * z + m[13]) <= room) hit |= 1 << c; } return hit;
  };
  const asShadow = (F: Fact, levels: number, hit: number): number => { let bits = 0; for (let c = 0; c < 4; c++) if (hit & 1 << c) for (let l = 0; l < F.levels; l++) if (levels & 1 << l) bits |= 1 << (4 + c * 4 + Math.min(l + (c + (look_.lite ? 1 : 0) > 1 ? 1 : 0), F.levels - 1)); return bits; };
  function look1(k: number, eye: V3, scale: number, boxes: Float32Array[]): void {
    const F = S.facts[k], f = S.sizes, C = F.cells; let bits = 0;
    for (let c = 0; c < C.length; c += 8) {
      const dist = Math.hypot(C[c] - eye[0], C[c + 1] - eye[1], C[c + 2] - eye[2]), R = C[c + 3], near = Math.max(0, dist - R - ROOM) / (scale * C[c + 5]); if (near > F.lod[3]) continue;
      const levels = between(F, near, (dist + R + ROOM) / (scale * C[c + 4])), hit = F.casts ? boxed(boxes, C[c], C[c + 1], C[c + 2], R * F.stretch + ROOM) : 0, open = F.open[c >> 3], could = (open ? levels : 0) | asShadow(F, levels, hit); if ((bits & could) === could) continue;
      if (!hit && (levels & levels - 1) === 0) { bits |= levels; continue; }
      for (let j = C[c + 6]; j < C[c + 7]; j++) {
        const o = F.members[j] * 12, sc = f[o + 3] || 1, d = Math.hypot(f[o] - eye[0], f[o + 1] - eye[1], f[o + 2] - eye[2]), slack = F.off * sc + ROOM, near1 = Math.max(0, d - slack - F.reach * sc) / (scale * sc); if (near1 > F.lod[3]) continue;
        const own = between(F, near1, (d + slack) / (scale * sc)); if (open && S.wide[F.members[j] >> 5] >>> (F.members[j] & 31) & 1) bits |= own; if (hit) bits |= asShadow(F, own, boxed(boxes, f[o], f[o + 1], f[o + 2], F.reach * sc * F.stretch + slack)); if ((bits & could) === could) break;
      }
    }
    if (bits !== F.bits) { F.bits = bits; stale = true; }
  }
  function survey(eye: V3, ahead: V3, scale: number, boxes: Float32Array[]): void {
    const n = S.facts.length; if (!n) return; boxes.forEach((m, i) => { sizes[i] = Math.hypot(m[0], m[4], m[8]); });
    // `from` is where the camera stood for the oldest answer still in use
    const jump = S.fresh || Math.abs(scale / zoom - 1) > 0.05 || Math.hypot(eye[0] - from[0], eye[1] - from[1], eye[2] - from[2]) > ROOM * 0.85 || ahead[0] * facing[0] + ahead[1] * facing[1] + ahead[2] * facing[2] < Math.cos(TURN);
    if (jump) { for (let k = 0; k < n; k++) look1(k, eye, scale, boxes); turnAt = 0; from = next_.eye = [...eye]; facing = next_.ahead = [...ahead]; zoom = scale; S.fresh = false; }
    else for (let i = Math.ceil(n / 5); i > 0; i--) { look1(turnAt, eye, scale, boxes); if (++turnAt >= n) { turnAt = 0; from = next_.eye; facing = next_.ahead; next_ = { eye: [...eye], ahead: [...ahead] }; break; } }
    if (!stale && recordedAt === lib.version) return record(); if (recordedAt !== lib.version) { forget(); recordedAt = lib.version; } stale = false; calls = 0;
    // solid before cut-out, near levels before far ones
    for (const x of wantedSpot) x.length = 0;
    for (let v = 0; v < 5; v++) { const out = wanted[v]; out.length = 0; for (let order = 0; order < 3; order++) for (let l = 0; l < 4; l++) { const key = order * 20 + v * 4 + l, bit = 1 << (v * 4 + l); for (let k = 0; k < n; k++) { const F = S.facts[k]; if (!(F.bits & bit)) continue; const its = F.groups.get(key); if (its) { out.push(bundle(k, key, its)); calls += its.length; if (v === 2) for (let i = 0; i < lampViews; i++) wantedSpot[i].push(bundle(k, key, its, i)); } } } }
  }
  let next_: { eye: V3; ahead: V3 } = { eye: [1e9, 0, 0], ahead: [0, 0, 1] };

  /** Moving things are few, so the CPU decides which of them a view needs. `box` = shadow box of a cascade, undefined for the camera. */
  const inside = (c: V3, r: number, box?: Float32Array, look1: Float32Array = look) => {
    if (!box) { for (let i = 0; i < 24; i += 4) if (look1[i] * c[0] + look1[i + 1] * c[1] + look1[i + 2] * c[2] + look1[i + 3] < -r) return false; return true; }
    for (let a = 0; a < 2; a++) if (Math.abs(box[a] * c[0] + box[a + 4] * c[1] + box[a + 8] * c[2] + box[a + 12]) > 1 + r * Math.hypot(box[a], box[a + 4], box[a + 8])) return false; return true;
  };
  const drawDyn = (p: GPURenderPassEncoder, shadow: boolean, box?: Float32Array, planes?: Float32Array) => {
    p.setVertexBuffer(0, lib.vertices()); p.setIndexBuffer(lib.indices(), 'uint32');
    for (const it of dynItems) {
      if (it.cast !== shadow || it.prim.mat.glass || !inside(it.c, it.r, box, planes)) continue; const kind = it.skin ? 'skin' : 'dyn'; p.setPipeline(pipe(kind, it.prim.mat, shadow)); if (it.skin) p.setVertexBuffer(1, lib.skins());
      p.setBindGroup(2, it.prim.mat.group); p.drawIndexed(it.prim.count, 1, it.prim.first, it.prim.base, it.at);
    }
  };
  /** With baked shadows: whoever throws one into the maps, noted as a sphere; nothing that is smaller than a hand's width, and of everything the coarsest form: its outline is all that arrives. */
  const throwing: { c: V3; r: number }[] = [], balls: { c: V3; r: number }[] = [], shadowed = (c: V3, r: number): boolean => { if (!look_.baked) return true; if (r < 0.2) return false; const b = balls[throwing.length] ??= { c: [0, 0, 0], r: 0 }; b.c[0] = c[0]; b.c[1] = c[1]; b.c[2] = c[2]; b.r = r; throwing.push(b); return true; }, coarse = (m: Model, L: Model['lods'][0]) => (look_.baked ? m.lods[Math.min(2, m.lods.length - 1)] : L);
  const putMatrix = (o: number, m: ArrayLike<number>) => { for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) dyn[o + r * 4 + c] = m[c * 4 + r]; };
  let frameGroup: GPUBindGroup | null = null, litGroup: GPUBindGroup | null = null;
  /** For tests: the arguments of all draws as they were for the last picture. */
  const drawn = async (): Promise<Uint32Array> => {
    if (soft) { const a = new Uint32Array(S.draws * 5); for (const its of S.order) for (const it of its) { a[it.index * 5] = it.prim.count; a[it.index * 5 + 1] = S.cull.count[it.list]; } return a; }
    const b = g.device.createBuffer({ size: S.args.size, usage: U.copyDst | U.mapRead }), e = g.device.createCommandEncoder(); e.copyBufferToBuffer(S.args, 0, b, 0, S.args.size); g.queue.submit([e.finish()]); await b.mapAsync(1); const a = new Uint32Array(b.getMappedRange()).slice(); b.destroy(); return a;
  };

  return {
    viewLayout, get instances() { return { file: S.file, buffer: S.instBuf, names: S.used }; }, get count() { return S.n; },
    hide(i, away) { if (away) hidden.add(i); else hidden.delete(i); const k = S.slot[i] ?? -1; if (k >= 0) { const o = k * 12, size = away ? 0 : S.sizes[o + 3]; g.queue.writeBuffer(S.instBuf, k * 48, new Float32Array([S.sizes[o], S.sizes[o + 1], S.sizes[o + 2], size])); S.cull?.hide(k, size); } },
    warm,
    async fill(f, chores) {
      const it = place(f); let next: Placed | null = null;
      while (!next) { await chores?.turn(); do { const r = it.next(); if (r.done) next = r.value; } while (!next && !chores?.over); }
      const old = S; S = next; for (const i of hidden) this.hide(i, true); regroup(); settle(); forget(); S.fresh = true;
      void g.queue.onSubmittedWorkDone().then(() => { for (const b of old.gone) b.destroy(); });
    },
    begin(eye) { nd = 0; nj = 0; dynItems.length = 0; draws?.begin(); throwing.length = 0; if (eye) lens = eye; }, footing: null, casters: () => (S.loose.length ? [...throwing, ...S.loose] : throwing),
    add(d) {
      const m = lib.models.get(d.model); if (!m || nd >= MAX_DYN) return; const o = nd * ROW;
      putMatrix(o, d.m); if (!soft) putMatrix(o + 12, d.prev); dyn.set(d.tint ?? WHITE, o + TINT); dyn[o + TINT + 3] = 1; dyn.set(d.extra ?? NONE, o + TINT + 4);
      const r = m.radius * 1.05; for (let a = 0; a < 3; a++) mid[a] = d.m[a] * m.center[0] + d.m[a + 4] * m.center[1] + d.m[a + 8] * m.center[2] + d.m[a + 12];
      const L = m.lods[levelOf(m, d.lod ?? 0, mid, CAR.test(d.model) ? CARS : 1)]; if (this.footing) dyn[o + TINT + 3] = standsOn(...this.footing(mid[0], mid[1], mid[2]));
      put(d.hidden ? null : L, d.shadow !== false && shadowed(mid, r) ? coarse(m, L) : null, nd++, false, mid, r);
    },
    addSkinned(d) { // a row for each part, because each has another colour
      const m = lib.models.get(d.model), k = d.joints.length / 4; if (!m || nj + k * 2 > MAX_JOINTS) return; const L = m.lods[d.hold && m.miss ? 0 : levelOf(m, d.lod, d.center, PEOPLE)]; if (nd + L.prims.length > MAX_DYN) return; jt.set(d.joints, nj * 4); if (!soft) jt.set(d.prev, (nj + k) * 4);
      const ground = this.footing ? standsOn(...this.footing(d.center[0], d.center[1], d.center[2])) : 1;
      for (let i = 0; i < L.prims.length; i++) { const { mat, part = i } = L.prims[i], o = (nd + part) * ROW + TINT; dyn.set(d.tints(mat.name), o); dyn[o + 3] = ground; dyn[o + 4] = d.flutter; dyn[o + 5] = nj; dyn[o + 6] = k; dyn[o + 7] = 0; }
      put(d.hidden ? null : L, d.shadow !== false && shadowed(d.center, 1.5) ? coarse(m, L) : null, nd, true, d.center, 1.5); nd += L.prims.length; nj += soft ? k : k * 2;
    },
    setView(slot, m, opts) { const v = views[slot]; v.d.set(m); if (opts) v.d.set(opts, 16); write(g, v.b, 0, v.d); },
    viewGroup: slot => views[slot].group,
    prepare(enc, planes, cascades, active, eye, lodScale, density = 1, ahead = [0, 0, 1]) {
      fine = lodScale;
      look.set(planes.subarray(0, 24)); tell(); if (!soft) survey(eye, ahead, lodScale, cascades.slice(0, look_.lite ? 2 : CASCADES));
      if (nd) write(g, dynBuf, 0, dyn, nd * ROW * 4); if (nj) write(g, jointBuf, 0, jt, nj * 16);
      // with baked shadows only the few light things that stand around go into the maps: most of the time there is nothing to look for
      if (look_.baked && !S.loose.some(o => Math.abs(o.c[0] - eye[0]) + Math.abs(o.c[2] - eye[2]) < 130)) active = [false, false, false, false];
      if (draws) { calls = 0; S.cull.run(planes, cascades, active, eye, lodScale, density); if (draws.prepare(S.cull, planes, cascades)) regroup(); return; }
      cu.set(planes.subarray(0, 24)); cascades.forEach((c, i) => cu.set(c, 24 + i * 16)); cu.set([...eye, lodScale], 88); cu.set(active.map(a => (a ? 1 : 0)), 92); cu[96] = density; cu[97] = look_.lite ? 1 : 0; write(g, cub, 0, cu); write(g, S.counts, 0, S.zero);
      if (!S.n) return; const p = enc.beginComputePass({ label: 'cull' }); p.setPipeline(cullPass.pipeline); p.setBindGroup(0, S.cg); p.dispatchWorkgroups(Math.ceil(S.n / 64)); p.setPipeline(argPass.pipeline); p.setBindGroup(0, S.ag); p.dispatchWorkgroups(Math.ceil(S.draws / 64)); p.end();
    },
    draw(p) { if (draws) { calls += draws.draw(p, 0); return; } drawDyn(p, false); if (wanted[0].length) p.executeBundles(wanted[0]); }, get calls() { return calls; },
    drawShadow(p, c) { if (draws) { calls += draws.draw(p, c + 1); return; } drawDyn(p, true, views[c + 1].d); if (wanted[c + 1].length) p.executeBundles(wanted[c + 1]); },
    drawSpot(p, i, planes) { drawDyn(p, true, undefined, planes); if (wantedSpot[i].length) p.executeBundles(wantedSpot[i]); }, spots(n) { if (n !== lampViews) { lampViews = n; stale = true; ahead_ = 0; } },
    drawGlass(p, pipes) {
      if (draws) { draws.glass(p, pipes); return; }
      p.setVertexBuffer(0, lib.vertices()); p.setIndexBuffer(lib.indices(), 'uint32');
      for (const it of dynItems) if (it.prim.mat.glass) { p.setPipeline(it.skin ? pipes.skin : pipes.dyn); if (it.skin) p.setVertexBuffer(1, lib.skins()); p.setBindGroup(2, it.prim.mat.group); p.drawIndexed(it.prim.count, 1, it.prim.first, it.prim.base, it.at); }
      if (S.glass.length) p.setPipeline(pipes.inst); for (const it of S.glass) {
        p.setBindGroup(2, it.prim.mat.group); p.setVertexBuffer(1, S.list, it.at); p.drawIndexedIndirect(S.args, it.index * 20);
      }
    },
    setFrame(fg, lit = fg) { if (fg === frameGroup && lit === litGroup) return; frameGroup = fg; litGroup = lit; forget(); },
    async check() {
      const a = await drawn(); const missing: string[] = [], tris = [0, 0, 0, 0, 0], by = new Map<string, [number, number]>(); let all = 0;
      S.items.forEach((its, v) => { for (const it of its) { all++; const n = a[it.index * 5 + 1], k = Math.floor(it.slot / 20), asked = soft ? n : S.facts[k].bits & 1 << it.slot % 20, name = S.used[k]; tris[v] += a[it.index * 5] / 3 * n; if (asked) { const c = by.get(name) ?? [0, 0]; c[v ? 1 : 0]++; by.set(name, c); } else if (n) missing.push(`view ${v} ${name} level ${it.slot % 4}: ${n}`); } }); return { missing, tris, all, by };
    },
    async tally() {
      const a = await drawn(); const out: { view: number; model: string; lod: number; n: number; tris: number }[] = [];
      S.items.forEach((its, v) => { const by = new Map<number, { n: number; tris: number }>(); for (const it of its) { const c = a[it.index * 5], n = a[it.index * 5 + 1], o = by.get(it.slot) ?? { n: 0, tris: 0 }; o.n = Math.max(o.n, n); o.tris += c / 3 * n; by.set(it.slot, o); } for (const [slot, o] of by) if (o.n) out.push({ view: v, model: S.used[Math.floor(slot / 20)], lod: slot % 4, n: o.n, tris: o.tris }); });
      if (draws) for (const view of [0, 1, 2]) out.push({ view, model: 'moving', lod: 0, ...draws.moved(view) }); for (const it of dynItems) if (!it.cast) out.push({ view: 0, model: 'moving', lod: 0, n: 1, tris: it.prim.count / 3 }); return out;
    },
  };
}
