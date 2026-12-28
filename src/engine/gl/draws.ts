/** What the scene draws with WebGL, sorted so that few calls do it: everything of one pipeline whose pictures lie in the same textures goes over in one (gl/pieces.ts). Between two calls only the pipeline or the textures change.
 *  Which things stand in which view is found out by gl/cull.ts; who moves, and in which view he is seen, is asked here. */
import type { Gpu } from '../gpu.ts';
import type { Library, Lod, Material, Prim } from '../models.ts';
import { type Cull, LISTS } from './cull.ts';
import { type Batch, batch, createLists, piece, release } from './pieces.ts';

type Kind = 'inst' | 'dyn' | 'skin';
/** A piece of a thing that stands still, and its list in gl/cull.ts. */
export interface Still { prim: Prim; list: number }
/** Everything that one call draws: `mat` is one of its materials, all of them need the same pipeline, which `stage` stands for. */
interface Pack extends Batch { kind: Kind; mat: Material; stage: string; group: number; stills: Still[]; /** Of `stills`: list, corners and first corner one after the other. */ row: Int32Array }
interface Mover { shown: Lod | null; casts: Lod | null; row: number; bones: boolean }

export interface Draws {
  /** Numbers of the lists, for group 1; another one after `prepare` has said so. */ readonly table: GPUBuffer;
  /** Sorts what stands still, by view, and its glass. `levels`: the levels of each kind. */ settle(views: readonly (readonly Still[])[], glass: readonly Still[], levels: readonly (readonly Lod[])[]): void;
  begin(): void;
  /** Something that moves: the level that the eye sees and the one that throws the shadow (null: none), its row in the table of what moves (of somebody with bones: the first of them), and a sphere around it. */ add(shown: Lod | null, casts: Lod | null, row: number, bones: boolean, c: ArrayLike<number>, r: number): void;
  /** Makes the lists of all views and sends them. `planes`: borders of what the camera sees, `boxes`: the shadow boxes. True if the table is another one now. */ prepare(cull: Cull, planes: Float32Array, boxes: readonly Float32Array[], active: readonly boolean[]): boolean;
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
  /** Of what stands still: all pieces there can be, by view, and the glass. */ let still: Pack[][] = [], panes: Pack[] = [], meshes: Int32Array = new Int32Array(0);
  /** Of what moves: filled anew for each view. */ const busy: Pack[][] = [[], []], clear: Pack[] = [], known: WeakMap<Prim, Pack>[] = [new WeakMap(), new WeakMap(), new WeakMap()], lods: Lod[] = [], boned: boolean[] = [];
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
      const mesh = lists.mesh(view, i), lod = lods[mesh], times = lists.times(view, mesh); for (const prim of view ? lod.casts : lod.prims) { if (prim.mat.glass !== glass) continue; let k = known[which].get(prim); if (!k) known[which].set(prim, k = packOf(packs, boned[mesh] ? 'skin' : 'dyn', prim.mat, view > 0)); piece(k, prim.count, prim.first, times); }
    } return packs;
  };
  /** Puts what stands still into its pack, as often as gl/cull.ts has found it. */
  const stand = (k: Pack, count: Uint32Array) => { const { row } = k; for (let i = 0; i < row.length; i += 3) { const times = count[row[i]]; if (times) piece(k, row[i + 1], row[i + 2], times); } }; let count: Uint32Array = new Uint32Array(0);
  const lay = (packs: Pack[]) => { for (const k of packs) k.row = Int32Array.from(k.stills.flatMap(({ prim, list }) => [list, prim.count, prim.first])); return packs; };
  return {
    get table() { return lists.table; },
    settle(all, glass, levels) {
      // near levels first: what is close by hides what is far away
      still = all.map((items, view) => { const packs: Pack[] = []; for (const it of items) packOf(packs, 'inst', it.prim.mat, view > 0).stills.push(it); for (const k of packs) k.stills.sort((a, b) => a.list % 4 - b.list % 4 || a.list - b.list); return lay(packs); });
      panes = []; for (const it of glass) packOf(panes, 'inst', it.prim.mat, false).stills.push(it); lay(panes); meshes = new Int32Array(levels.length * 4).fill(-1); levels.forEach((l, k) => l.forEach((x, i) => { if (i < 4 && x.prims.length) meshes[k * 4 + i] = x.prims[0].mesh!; }));
    },
    begin() { n = 0; },
    add(shown, casts, row, bones, c, r) { if (n >= most) return; const o = n * 4, m = movers[n++] ??= { shown, casts, row, bones }; m.shown = shown; m.casts = casts; m.row = row; m.bones = bones; balls[o] = c[0]; balls[o + 1] = c[1]; balls[o + 2] = c[2]; balls[o + 3] = r; },
    prepare(cull, planes, boxes, active) {
      lists.begin(); for (let v = 0; v < views; v++) {
        if (v && !active[v - 1]) continue; const b = boxes[v - 1], wide = v ? Math.hypot(b[0], b[4], b[8]) : 0, high = v ? Math.hypot(b[1], b[5], b[9]) : 0;
        for (let i = 0; i < n; i++) {
          const m = movers[i], lod = v ? m.casts : m.shown; if (!lod?.prims.length) continue; const x = balls[i * 4], y = balls[i * 4 + 1], z = balls[i * 4 + 2], r = balls[i * 4 + 3]; let seen = true;
          if (v) seen = Math.abs(b[0] * x + b[4] * y + b[8] * z + b[12]) <= 1 + r * wide && Math.abs(b[1] * x + b[5] * y + b[9] * z + b[13]) <= 1 + r * high; else for (let p = 0; p < 24; p += 4) if (planes[p] * x + planes[p + 1] * y + planes[p + 2] * z + planes[p + 3] < -r) { seen = false; break; }
          if (!seen) continue; const mesh = lod.prims[0].mesh!; lods[mesh] = lod; boned[mesh] = m.bones; lists.move(v, mesh, m.row);
        }
      }
      const { start } = cull; count = cull.count; lists.stand(cull.ids, cull.used); for (let k = 0; k * 4 < meshes.length; k++) for (let v = 0; v < views; v++) for (let l = 0; l < 4; l++) { const q = k * LISTS + v * 4 + l; if (count[q] && meshes[k * 4 + l] >= 0) lists.start(v, meshes[k * 4 + l], start[q]); }
      return lists.send();
    },
    draw(p, view) {
      p.setIndexBuffer(lib.indices(), 'uint32'); for (const k of still[view]) stand(k, count); return goAll(p, load(view, false), view) + goAll(p, still[view], view);
    },
    glass(p, pipes) { p.setIndexBuffer(lib.indices(), 'uint32'); for (const k of load(0, true)) if (k.n) go(p, k, pipes[k.kind]); for (const k of panes) { stand(k, count); if (k.n) go(p, k, pipes.inst); } },
    moved(view) { let tris = 0, sum = 0; for (let i = 0, end = lists.meshes(view); i < end; i++) { const mesh = lists.mesh(view, i), t = lists.times(view, mesh); sum += t; for (const prim of view ? lods[mesh].casts : lods[mesh].prims) tris += prim.count / 3 * t; } return { n: sum, tris }; },
  };
}
