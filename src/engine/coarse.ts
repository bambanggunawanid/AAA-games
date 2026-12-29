/** The models as the light way draws them, made by tools/bake-coarse.mjs. A level is only a list of triangles between corners that the model file holds anyway, so all of them together take about a megabyte.
 *  Of a model that is in here nothing else is taken: what the light way never draws, above all the finest level of riders, cars and trees, never gets into the memory of the graphics card.
 *  The file (world/coarse.png, 8 bit grey, no picture of anything): length of the head, the head as JSON, and then the corners of all triangles, each as the step from the one before, in bytes of 7 bits.
 *  No clock and no graphics card in here. */
import type { Accessor, GPrim, Gltf } from './files.ts';

/** Part of a level: the node and the primitive that its corners belong to, how many triangles (0: all of them, as they are) and where their corners begin in the file, and where to it is moved, if anywhere. */
export type Piece = [node: string, prim: number, triangles: number, at: number, move?: number[]];
/** `miss`: how far each level lies beside the finest one of the file, in metres; not known of what has leaves. `cast`: a body that only throws shadows. */
export interface Light { miss?: number[]; levels: Piece[][]; cast?: Piece[] }
/** What belongs to one model file. `prims`: corners and triangles of every node that is used: if they are others by now, the lists are worth nothing. */
export interface Share { sum: string; prims: Record<string, [number, number][]>; models: Record<string, Light> }
export interface Coarse { files: Record<string, Share>; steps: Uint8Array }

export function readCoarse(p: { data: Uint8Array | Uint16Array }): Coarse | null {
  const b = p.data; if (!(b instanceof Uint8Array) || b.length < 8) return null; const n = new DataView(b.buffer, b.byteOffset).getUint32(0, true); if (n > b.length - 4) return null;
  const head = JSON.parse(new TextDecoder().decode(b.subarray(4, 4 + n))) as { v: number; files: Record<string, Share> }; return head.v === 1 ? { files: head.files, steps: b.subarray(4 + n) } : null;
}
/** Corners of so many triangles. */
export function walk(steps: Uint8Array, at: number, triangles: number): Uint32Array {
  const list = new Uint32Array(triangles * 3); let v = 0; for (let i = 0; i < list.length; i++) { let x = 0, s = 0, c; do { c = steps[at++]; x |= (c & 127) << s; s += 7; } while (c & 128); v += x & 1 ? -(x + 1 >> 1) : x >> 1; list[i] = v; } return list;
}

/** A primitive with these triangles only, and no more corners than they need. */
function part(p: GPrim, list: Uint32Array, move?: readonly number[]): GPrim {
  const nth = new Int32Array(p.attrs.POSITION.count).fill(-1), used: number[] = [], indices = new Uint32Array(list.length); for (let i = 0; i < list.length; i++) { const v = list[i]; if (nth[v] < 0) nth[v] = used.push(v) - 1; indices[i] = nth[v]; }
  const attrs: Record<string, Accessor> = {}; for (const [k, a] of Object.entries(p.attrs)) { const { size, data } = a, d = new (data.constructor as new (n: number) => Accessor['data'])(used.length * size); for (let i = 0; i < used.length; i++) for (let c = 0; c < size; c++) d[i * size + c] = data[used[i] * size + c] + (move && k === 'POSITION' ? move[c] : 0); attrs[k] = { ...a, data: d, count: used.length }; }
  return { attrs, indices, material: p.material };
}

/** The model file with the levels of the light way in place of its own: node `<model>_LOD<n>` for each of them, or the name that it had, and `<model>_CAST` for bodies that throw shadows. Throws if the file is
 *  another one than when the lists were made. */
export function lightened(src: Gltf, share: Share, steps: Uint8Array): Gltf {
  const of = new Map(src.nodes.map(n => [n.name, n])), prims = (n: string) => src.meshes[of.get(n)?.mesh ?? -1]?.prims ?? [];
  for (const [n, list] of Object.entries(share.prims)) { const own = prims(n); if (own.length !== list.length || own.some((p, i) => p.attrs.POSITION.count !== list[i][0] || p.indices.length !== list[i][1] * 3)) throw new Error(`${n} has changed: node tools/bake-coarse.mjs`); }
  const nodes = src.nodes.map(n => ({ ...n })), meshes = src.meshes.slice(), at = (n: string) => nodes.findIndex(x => x.name === n);
  for (const [name, m] of Object.entries(share.models)) {
    // built only when somebody asks for it, one after the other: all at once they would hold up the ride
    const build = (pieces: readonly Piece[]) => { let done: GPrim[] | null = null; return meshes.push({ name, get prims() { return done ??= pieces.map(([n, k, triangles, from, move]) => (triangles ? part(prims(n)[k], walk(steps, from, triangles), move) : prims(n)[k])); } }) - 1; };
    // the nodes of the file keep their places in the list, because others know them by number
    const own = at(`${name}_LOD0`), home = own < 0 ? at(name.slice(name.indexOf('/') + 1)) : own, base = nodes[home] ?? nodes[at(m.levels[0][0][0])], made = m.levels.map(build);
    for (let l = 0; l < 10; l++) { const i = at(`${name}_LOD${l}`); if (i >= 0) nodes[i].mesh = made[l] ?? -1; else if (l === 0 && home >= 0) nodes[home].mesh = made[0]; else if (l < made.length) nodes.push({ ...base, name: `${name}_LOD${l}`, mesh: made[l], children: [] }); }
    if (m.cast) nodes.push({ ...base, name: `${name}_CAST`, mesh: build(m.cast), children: [] });
  }
  return { ...src, nodes, meshes };
}
