/** What the scene draws with WebGL, sorted so that few calls do it: everything of one pipeline whose pictures lie in the same textures goes over in one (gl/pieces.ts). Between two calls only the pipeline or the textures change.
 *  Which things stand in which view is found out by gl/cull.ts; who moves, and in which view he is seen, is asked here. */
import type { Gpu } from '../gpu.ts';
import type { Library, Lod, Material, Prim } from '../models.ts';
import type { V3 } from '../math.ts';
import { type Cull, LISTS } from './cull.ts';
import { type Batch, batch, createLists, piece, release } from './pieces.ts';

type Kind = 'inst' | 'dyn' | 'skin';
/** A piece of a thing that stands still, and its list in gl/cull.ts. */
export interface Still { prim: Prim; list: number }
/** Everything that one call draws: `mat` is one of its materials, all of them need the same pipeline. */
interface Pack extends Batch { kind: Kind; mat: Material; group: GPUBindGroup; rank: string; stills: Still[] }
interface Mover { shown: Lod | null; casts: Lod | null; row: number; bones: boolean; c: V3; r: number }

export interface Draws {
  /** Numbers of the lists, for group 1; another one after `prepare` has said so. */ readonly table: GPUBuffer;
  /** Sorts what stands still, by view, and its glass. `levels`: the levels of each kind. */ settle(views: readonly (readonly Still[])[], glass: readonly Still[], levels: readonly (readonly Lod[])[]): void;
  begin(): void;
  /** Something that moves: the level that the eye sees and the one that throws the shadow (null: none), its row in the table of what moves (of somebody with bones: the first of them), and a sphere around it. */ add(shown: Lod | null, casts: Lod | null, row: number, bones: boolean, c: ArrayLike<number>, r: number): void;
  /** Makes the lists of all views and sends them. True if the table is another one now. */ prepare(cull: Cull, active: readonly boolean[], seen: (view: number, c: V3, r: number) => boolean): boolean;
  /** Returns how many pieces that were. */ draw(p: GPURenderPassEncoder, view: number): number;
  glass(p: GPURenderPassEncoder, pipes: Record<Kind, GPURenderPipeline>): void;
  /** Triangles of what moved in a view, for tests and tuning. */ moved(view: number): { n: number; tris: number };
}

export function createDraws(g: Gpu, lib: Library, views: number, most: number, pipe: (kind: Kind, m: Material, shadow: boolean) => GPURenderPipeline): Draws {
  const lists = createLists(g, views, most), names = new Map<GPUBindGroup, number>(), nameOf = (x: GPUBindGroup) => { let n = names.get(x); if (n === undefined) names.set(x, n = names.size); return n; };
  /** Those of the same rank go into one call. Shadows of what has no holes look at no picture, so all of them are one. Solid things come before leaves. */
  const rank = (m: Material, shadow: boolean) => (shadow ? (m.cutout ? `2 ${nameOf(m.group)}` : `1 ${m.number! >> 8}`) : `${m.order}${m.twoSided ? 2 : 1}${m.rock ? 2 : 1} ${nameOf(m.group)}`);
  const packOf = (packs: Pack[], kind: Kind, m: Material, shadow: boolean): Pack => { const r = `${kind === 'skin' ? 0 : 1} ${rank(m, shadow)}`; let k = packs.find(x => x.rank === r); if (!k) { packs.push(k = { ...batch(), kind, mat: m, group: m.group, rank: r, stills: [] }); packs.sort((a, b) => (a.rank < b.rank ? -1 : a.rank > b.rank ? 1 : 0)); } return k; };
  /** Of what stands still: all pieces there can be, by view, and the glass. */ let still: Pack[][] = [], panes: Pack[] = [], meshes: Int32Array = new Int32Array(0);
  /** Of what moves: filled anew for each view. */ const busy: Pack[][] = [[], []], clear: Pack[] = [], known: WeakMap<Prim, Pack>[] = [new WeakMap(), new WeakMap(), new WeakMap()], lods: Lod[] = [], boned: boolean[] = [];
  const movers: Mover[] = []; let n = 0;
  const go = (p: GPURenderPassEncoder, k: Pack, pipeline: GPURenderPipeline): number => { const { n } = k; if (!n) return 0; p.setPipeline(pipeline); p.setBindGroup(2, k.group); p.setVertexBuffer(0, k.kind === 'skin' ? lib.skins() : lib.vertices()); release(p, k); return n; };
  /** Puts what moves in a view into its packs. */
  const load = (view: number, glass: boolean) => {
    const which = glass ? 2 : view ? 1 : 0, packs = glass ? clear : busy[which]; for (let i = 0, end = lists.meshes(view); i < end; i++) {
      const mesh = lists.mesh(view, i), lod = lods[mesh], times = lists.times(view, mesh); for (const prim of view ? lod.casts : lod.prims) { if (prim.mat.glass !== glass) continue; let k = known[which].get(prim); if (!k) known[which].set(prim, k = packOf(packs, boned[mesh] ? 'skin' : 'dyn', prim.mat, view > 0)); piece(k, prim.count, prim.first, times); }
    } return packs;
  };
  const stand = (k: Pack, count: Uint32Array) => { for (const { prim, list } of k.stills) { const times = count[list]; if (times) piece(k, prim.count, prim.first, times); } }; let count: Uint32Array = new Uint32Array(0);
  return {
    get table() { return lists.table; },
    settle(all, glass, levels) {
      // near levels first: what is close by hides what is far away
      still = all.map((items, view) => { const packs: Pack[] = []; for (const it of items) packOf(packs, 'inst', it.prim.mat, view > 0).stills.push(it); for (const k of packs) k.stills.sort((a, b) => a.list % 4 - b.list % 4 || a.list - b.list); return packs; });
      panes = []; for (const it of glass) packOf(panes, 'inst', it.prim.mat, false).stills.push(it); meshes = new Int32Array(levels.length * 4).fill(-1); levels.forEach((l, k) => l.forEach((x, i) => { if (i < 4 && x.prims.length) meshes[k * 4 + i] = x.prims[0].mesh!; }));
    },
    begin() { n = 0; },
    add(shown, casts, row, bones, c, r) { const m = movers[n++] ??= { shown, casts, row, bones, c: [0, 0, 0], r }; m.shown = shown; m.casts = casts; m.row = row; m.bones = bones; m.c[0] = c[0]; m.c[1] = c[1]; m.c[2] = c[2]; m.r = r; },
    prepare(cull, active, seen) {
      lists.begin(); for (let v = 0; v < views; v++) { if (v && !active[v - 1]) continue; for (let i = 0; i < n; i++) { const m = movers[i], lod = v ? m.casts : m.shown; if (!lod?.prims.length || !seen(v, m.c, m.r)) continue; const mesh = lod.prims[0].mesh!; lods[mesh] = lod; boned[mesh] = m.bones; lists.move(v, mesh, m.row); } }
      const { start } = cull; count = cull.count; lists.stand(cull.ids, cull.used); for (let k = 0; k * 4 < meshes.length; k++) for (let v = 0; v < views; v++) for (let l = 0; l < 4; l++) { const q = k * LISTS + v * 4 + l; if (count[q] && meshes[k * 4 + l] >= 0) lists.start(v, meshes[k * 4 + l], start[q]); }
      return lists.send();
    },
    draw(p, view) {
      let sum = 0; p.setIndexBuffer(lib.indices(), 'uint32'); for (const k of load(view, false)) sum += go(p, k, pipe(k.kind, k.mat, view > 0)); for (const k of still[view]) { stand(k, count); sum += go(p, k, pipe('inst', k.mat, view > 0)); } return sum;
    },
    glass(p, pipes) { p.setIndexBuffer(lib.indices(), 'uint32'); for (const k of load(0, true)) go(p, k, pipes[k.kind]); for (const k of panes) { stand(k, count); go(p, k, pipes.inst); } },
    moved(view) { let tris = 0, sum = 0; for (let i = 0, end = lists.meshes(view); i < end; i++) { const mesh = lists.mesh(view, i), t = lists.times(view, mesh); sum += t; for (const prim of view ? lods[mesh].casts : lods[mesh].prims) tris += prim.count / 3 * t; } return { n: sum, tris }; },
  };
}
