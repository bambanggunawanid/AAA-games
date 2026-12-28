/** What the scene draws with WebGL, sorted so that few calls do it: everything of one pipeline whose pictures lie in the same textures goes over in one (gl/pieces.ts). Between two calls only the pipeline or the textures change.
 *  Which things stand in which view is found out by gl/cull.ts; who moves, and in which view he is seen, is asked here. */
import type { Gpu } from '../gpu.ts';
import type { Library, Lod, Material, Prim } from '../models.ts';
import type { Cull } from './cull.ts';
import { type Batch, MESHES, batch, createLists, piece, release } from './pieces.ts';

type Kind = 'inst' | 'dyn' | 'skin';
/** A piece of a thing that stands still, and its list in gl/cull.ts. */
export interface Still { prim: Prim; list: number }
/** Everything that one call draws: `mat` is one of its materials, all of them need the same pipeline, which `stage` stands for. */
interface Pack extends Batch { kind: Kind; mat: Material; stage: string; group: number; stills: (Still & { run: number })[]; /** Of `stills`: run, corners and first corner one after the other. */ row: Int32Array }
interface Mover { shown: readonly Prim[] | null; casts: readonly Prim[] | null; row: number; bones: boolean }

export interface Draws {
  /** Numbers of the lists, for group 1; another one after `prepare` has said so. */ readonly table: GPUBuffer;
  /** Sorts what stands still, by view, and its glass. */ settle(views: readonly (readonly Still[])[], glass: readonly Still[]): void;
  begin(): void;
  /** Something that moves: the level that the eye sees and the one that throws the shadow (null: none), its row in the table of what moves (of somebody with bones: the first of them), and a sphere around it. */ add(shown: Lod | null, casts: Lod | null, row: number, bones: boolean, c: ArrayLike<number>, r: number): void;
  /** Makes the lists of all views and sends them. `planes`: borders of what the camera sees, `boxes`: the shadow boxes, also of those that are not drawn this time. True if the table is another one now. */ prepare(cull: Cull, planes: Float32Array, boxes: readonly Float32Array[]): boolean;
  /** Returns how many pieces that were. */ draw(p: GPURenderPassEncoder, view: number): number;
  glass(p: GPURenderPassEncoder, pipes: Record<Kind, GPURenderPipeline>): void;
  /** Triangles of what moved in a view, for tests and tuning. */ moved(view: number): { n: number; tris: number };
}

export function createDraws(g: Gpu, lib: Library, views: number, most: number, pipe: (kind: Kind, m: Material, shadow: boolean) => GPURenderPipeline): Draws {
  const lists = createLists(g, views, most), names = new Map<unknown, number>(), nameOf = (x: unknown) => { let n = names.get(x); if (n === undefined) names.set(x, n = names.size); return n; };
  /** Finds the pack for a material. Whoever has bones comes first, solid things before leaves. Shadows of what has no holes look at no picture, so all of them are one; those of leaves only look at the colour. */
  const packOf = (packs: Pack[], kind: Kind, m: Material, shadow: boolean): Pack => {
    const stage = `${kind === 'skin' ? 0 : 1}${m.order}${shadow ? '' : `${m.twoSided ? 2 : 1}${m.rock ? 2 : 1}`}`, group = shadow ? (m.cutout ? nameOf(m.tex![0]) * 256 : 0) + (m.number! >> 8) : nameOf(m.group);
    let k = packs.find(x => x.stage === stage && x.group === group); if (!k) { packs.push(k = { ...batch(), kind, mat: m, stage, group, stills: [], row: new Int32Array(0) }); packs.sort((a, b) => (a.stage < b.stage ? -1 : a.stage > b.stage ? 1 : a.group - b.group)); } return k;
  };
  /** Of what stands still: all pieces there can be, by view, and the glass. */ let still: Pack[][] = [], panes: Pack[] = [];
  /** And its runs, one for each mesh in each view: which lists of gl/cull.ts are drawn with it, as a rule one, and how many things that were this time. */
  let runs = { view: new Uint8Array(0), mesh: new Uint16Array(0), from: new Uint32Array(1), lists: new Uint32Array(0), often: new Uint32Array(0) };
  /** Of what moves: filled anew for each view. `made`: what a mesh consists of in the picture and in the shadows. */ const busy: Pack[][] = [[], []], clear: Pack[] = [], known: WeakMap<Prim, Pack>[] = [new WeakMap(), new WeakMap(), new WeakMap()], made: (readonly Prim[])[][] = [[], []], boned: boolean[] = [];
  /** Spheres of what moves: place and radius, four numbers each. They stay in here, because every number that goes from one function to the next would become an object for the garbage collector. */
  const movers: Mover[] = [], balls = new Float64Array(most * 4); let n = 0;
  /** Draws all packs that hold something, one pipeline after the other. Of those that are left the one comes next that has most textures in common with the last: that saves more than a quarter of what is bound. */
  const goAll = (p: GPURenderPassEncoder, packs: readonly Pack[], view: number): number => {
    let sum = 0, last: Pack | null = null; for (;;) {
      let next: Pack | null = null, most = -1; for (const k of packs) { if (!k.n || (next && k.stage !== next.stage)) continue; const a = k.mat.tex!, b = last?.mat.tex, same = b ? (a[0] === b[0] ? 1 : 0) + (a[1] === b[1] ? 1 : 0) + (a[2] === b[2] ? 1 : 0) : 0; if (same > most) { most = same; next = k; } }
      if (!next) return sum; sum += go(p, last = next, pipe(next.kind, next.mat, view > 0));
    }
  };
  const go = (p: GPURenderPassEncoder, k: Pack, pipeline: GPURenderPipeline): number => { const { n } = k; p.setPipeline(pipeline); p.setBindGroup(2, k.mat.group); p.setVertexBuffer(0, k.kind === 'skin' ? lib.skins() : lib.vertices()); release(p, k); return n; };
  /** Puts what moves in a view into its packs. */
  const load = (view: number, glass: boolean) => {
    const which = glass ? 2 : view ? 1 : 0, packs = glass ? clear : busy[which]; for (let i = 0, end = lists.meshes(view); i < end; i++) {
      const mesh = lists.mesh(view, i), times = lists.times(view, mesh); for (const prim of made[view ? 1 : 0][mesh]) { if (prim.mat.glass !== glass) continue; let k = known[which].get(prim); if (!k) known[which].set(prim, k = packOf(packs, boned[mesh] ? 'skin' : 'dyn', prim.mat, view > 0)); piece(k, prim.count, prim.first, times); }
    } return packs;
  };
  /** Puts what stands still into its pack, as often as gl/cull.ts has found it. */
  const stand = (k: Pack) => { const { row } = k, { often } = runs; for (let i = 0; i < row.length; i += 3) { const times = often[row[i]]; if (times) piece(k, row[i + 1], row[i + 2], times); } };
  return {
    get table() { return lists.table; },
    settle(all, glass) {
      const found = new Map<number, number[]>(), runOf = new Map<number, number>(); const sort = (items: readonly Still[], view: number): Pack[] => {
        const packs: Pack[] = [], home = new Map<Material, Pack>(), had = new Set<Prim>(); for (const { prim, list } of items) { // this comes while the game runs, when the rest of the models has arrived
          const q = view * MESHES + prim.mesh!; let own = found.get(q), k = home.get(prim.mat); if (!own) { runOf.set(q, found.size); found.set(q, own = []); } if (!own.includes(list)) own.push(list);
          if (had.has(prim)) continue; had.add(prim); if (!k) home.set(prim.mat, k = packOf(packs, 'inst', prim.mat, view > 0)); k.stills.push({ prim, list, run: runOf.get(q)! });
        }
        // near levels first: what is close by hides what is far away
        for (const { stills } of packs) stills.sort((a, b) => (a.list & 3) - (b.list & 3) || a.list - b.list);
        for (const k of packs) { k.row = new Int32Array(k.stills.length * 3); let at = 0; for (const { prim, run } of k.stills) { k.row[at++] = run; k.row[at++] = prim.count; k.row[at++] = prim.first; } } return packs;
      };
      still = all.map(sort); panes = sort(glass, 0); const keys = [...found.keys()], own = [...found.values()], from = new Uint32Array(own.length + 1); own.forEach((l, i) => { from[i + 1] = from[i] + l.length; });
      runs = { view: Uint8Array.from(keys, q => q / MESHES), mesh: Uint16Array.from(keys, q => q % MESHES), from, lists: Uint32Array.from(own.flat()), often: new Uint32Array(own.length) };
    },
    begin() { n = 0; },
    add(shown, casts, row, bones, c, r) { if (n >= most) return; const o = n * 4, m = movers[n++] ??= { shown: null, casts: null, row, bones }; m.shown = shown && shown.prims; m.casts = casts && casts.casts; m.row = row; m.bones = bones; balls[o] = c[0]; balls[o + 1] = c[1]; balls[o + 2] = c[2]; balls[o + 3] = r; },
    prepare(cull, planes, boxes) {
      lists.begin(); for (let v = 0; v < views; v++) {
        const b = boxes[v - 1], wide = v ? Math.hypot(b[0], b[4], b[8]) : 0, high = v ? Math.hypot(b[1], b[5], b[9]) : 0;
        for (let i = 0; i < n; i++) {
          const m = movers[i], own = v ? m.casts : m.shown; if (!own?.length) continue; const x = balls[i * 4], y = balls[i * 4 + 1], z = balls[i * 4 + 2], r = balls[i * 4 + 3]; let seen = true;
          if (v) seen = Math.abs(b[0] * x + b[4] * y + b[8] * z + b[12]) <= 1 + r * wide && Math.abs(b[1] * x + b[5] * y + b[9] * z + b[13]) <= 1 + r * high; else for (let p = 0; p < 24; p += 4) if (planes[p] * x + planes[p + 1] * y + planes[p + 2] * z + planes[p + 3] < -r) { seen = false; break; }
          if (!seen) continue; const mesh = own[0].mesh!; made[v ? 1 : 0][mesh] = own; boned[mesh] = m.bones; lists.move(v, mesh, m.row);
        }
      }
      const { ids, start, count } = cull, { view, mesh, from, lists: own, often } = runs; lists.rest(cull.used);
      for (let i = 0; i < often.length; i++) { let sum = 0; for (let j = from[i]; j < from[i + 1]; j++) { const q = own[j], many = count[q]; if (many) { lists.stand(view[i], mesh[i], ids, start[q], many); sum += many; } } often[i] = sum; }
      return lists.send();
    },
    draw(p, view) {
      p.setIndexBuffer(lib.indices(), 'uint32'); for (const k of still[view]) stand(k); return goAll(p, load(view, false), view) + goAll(p, still[view], view);
    },
    glass(p, pipes) { p.setIndexBuffer(lib.indices(), 'uint32'); for (const k of load(0, true)) if (k.n) go(p, k, pipes[k.kind]); for (const k of panes) { stand(k); if (k.n) go(p, k, pipes.inst); } },
    moved(view) { let tris = 0, sum = 0; for (let i = 0, end = lists.meshes(view); i < end; i++) { const mesh = lists.mesh(view, i), t = lists.times(view, mesh); sum += t; for (const prim of made[view ? 1 : 0][mesh]) tris += prim.count / 3 * t; } return { n: sum, tris }; },
  };
}
