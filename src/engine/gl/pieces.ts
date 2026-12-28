/** Many draws with one call. All models lie in one vertex buffer and one index buffer, their pictures in the layers of a few textures (gl/shelf.ts), the numbers of all materials in one uniform buffer. So nothing has to be bound
 *  between two draws, if only the shader knows what it draws; and it asks the corner itself. Every level of every model has pages of 32 corners of its own, and a table that stays says for each page which mesh it belongs to, of which
 *  material it is and which part of the mesh. A second table is made anew for every picture: for each view the place where the list of a mesh begins, then the lists, one number of a thing for each time that its mesh is drawn.
 *  A draw is then only a piece of the index buffer and how often it is wanted, and `drawIndexedIndirect` of gl/device.ts hands over as many as one likes at a time.
 *  What follows from it: a corner belongs to one mesh. Levels of a model may share a mesh, and several of them may throw the same shadow. `PIECES` in gl/patch.ts is the other half of this. */
import { type Gpu, type Slot, U, bind, layout } from '../gpu.ts';
import type { Place } from './shelf.ts';

/** Corners of a page as a shift. Pages from `BONED` on belong to the buffer of corners with bones, which counts by itself. */
export const PAGE = 5, BONED = 112 * 1024, PAGES = 128 * 1024;
/** The table of lists begins with those of what moves, short ones; then come the places where all lists begin, a row for each view; then everything that stands still. */
export const MOVED = 2048, MESHES = 1024;
/** Numbers of a material, and how many of them one uniform buffer holds: 16 KB are what every device takes. */
export const MATERIAL = 16, MATERIALS = 256;

/** A table of whole numbers, see gl/device.ts. */
export const numbers = (g: Gpu, label: string, count: number, stream: boolean): GPUBuffer => g.device.createBuffer({ label, size: count * 4, usage: U.storage | U.copyDst, stream, whole: true } as GPUBufferDescriptor);

/** Who owns which corner, and the materials. */
export interface Book {
  readonly pages: GPUBuffer; readonly layout: GPUBindGroupLayout;
  /** A number for the next level of a model. */ mesh(): number;
  /** The next corner after `n` at which a page begins. */ next(n: number): number;
  /** These corners are part number `part` of a mesh. */ mark(first: number, count: number, boned: boolean, mesh: number, material: number, part: number): void;
  /** Sends what has been marked since the last time. */ flush(): void;
  /** Takes on a material; where a picture is missing any other one is bound, and the shader does not look at it. Materials whose pictures lie in the same textures have the same group. */
  material(numbers: Float32Array, base: Place, normal: Place | null, orm: Place | null): Owned;
}
/** What a material gets: `tex` are the textures of its group. */
export interface Owned { group: GPUBindGroup; number: number; tex: readonly GPUTexture[] }
export function createBook(g: Gpu, slots: Slot[]): Book {
  const page = new Uint32Array(PAGES), pages = numbers(g, 'pages', PAGES, false), own = layout(g, 'material', slots), sheets: GPUBuffer[] = [], groups: { sheet: number; tex: GPUTexture[]; group: GPUBindGroup }[] = []; let meshes = 0, lo = PAGES, hi = 0, count = 0;
  return {
    pages, layout: own, next: n => (n + (1 << PAGE) - 1) >> PAGE << PAGE,
    mesh() { if (meshes >= MESHES) throw new Error(`more than ${MESHES} meshes, see gl/pieces.ts`); return meshes++; },
    mark(first, n, boned, mesh, material, part) {
      const at = (boned ? BONED : 0) + (first >> PAGE), end = (boned ? BONED : 0) + ((first + n - 1) >> PAGE); if (part > 63 || end >= (boned ? PAGES : BONED)) throw new Error('too many corners or parts, see gl/pieces.ts');
      page.fill((mesh | material % MATERIALS << 16 | part << 26) >>> 0, at, end + 1); lo = Math.min(lo, at); hi = Math.max(hi, end + 1);
    },
    flush() { // whole rows, those of the two buffers apart
      for (const [a, b] of [[lo, Math.min(hi, BONED)], [Math.max(lo, BONED), hi]]) if (b > a) { const from = a & ~1023, to = (b + 1023) & ~1023; g.queue.writeBuffer(pages, from * 4, page.buffer, from * 4, (to - from) * 4); } lo = PAGES; hi = 0;
    },
    material(m, base, normal, orm) {
      const number = count++, sheet = Math.floor(number / MATERIALS), at = number % MATERIALS, want = [base, normal, orm].map(p => p?.tex ?? null); if (at === 0) sheets.push(g.device.createBuffer({ label: `materials ${sheet}`, size: MATERIALS * MATERIAL * 4, usage: U.uniform | U.copyDst }));
      m[12] = base.layer + (normal?.layer ?? 0) * 256 + (orm?.layer ?? 0) * 65536; m[13] = orm ? 0 : 1; g.queue.writeBuffer(sheets[sheet], at * MATERIAL * 4, m.buffer as ArrayBuffer, m.byteOffset, MATERIAL * 4);
      // a group fits if it has the pictures that are there; what it lacks or has besides does not matter
      let found = groups.find(x => x.sheet === sheet && x.tex.every((t, i) => !want[i] || t === want[i])); if (!found) { const fill = want.map((t, i) => t ?? groups.findLast(x => x.sheet === sheet)?.tex[i] ?? base.tex); groups.push(found = { sheet, tex: fill, group: bind(g, own, [sheets[sheet], ...fill], `materials ${groups.length}`) }); }
      return { group: found.group, number, tex: found.tex };
    },
  };
}

/** The lists of one picture. */
export interface Lists {
  /** Made anew when it grows: then whoever has it in a group makes that group anew. */ readonly table: GPUBuffer;
  begin(): void;
  /** One more of a mesh that moves, in a view. */ move(view: number, mesh: number, id: number): void;
  /** How often each mesh that moves is drawn in a view, and which of them there are. */ times(view: number, mesh: number): number; meshes(view: number): number; mesh(view: number, i: number): number;
  /** After the last `move`: so many things that stand still are to come. */ rest(count: number): void;
  /** A mesh that stands still, in a view: these of `ids` are drawn with it. When several levels share a mesh they come one right after the other. */ stand(view: number, mesh: number, ids: Uint32Array, from: number, count: number): void;
  /** Sends everything; true if the table is another one now. */ send(): boolean;
}
export function createLists(g: Gpu, views: number, most: number): Lists {
  const HEAD = MOVED + views * MESHES, often = new Uint16Array(views * MESHES), who = new Uint16Array(views * MESHES), many = new Int32Array(views), at = new Int32Array(views * MESHES), pairs = new Int32Array(Math.max(1, most) * views * 2); let out = new Uint32Array(HEAD + 28 * 1024), room = out.length, table = numbers(g, 'lists', room, true), n = 0, used = 0;
  return {
    get table() { return table; }, times: (view, mesh) => often[view * MESHES + mesh], meshes: view => many[view], mesh: (view, i) => who[view * MESHES + i],
    begin() { often.fill(0); many.fill(0); out.fill(0, MOVED, HEAD); n = used = 0; },
    move(view, mesh, id) { const q = view * MESHES + mesh; if (n * 2 >= pairs.length) return; if (!often[q]++) who[view * MESHES + many[view]++] = mesh; pairs[n * 2] = q; pairs[n * 2 + 1] = id; n++; },
    rest(count) {
      let to = 0; for (let v = 0; v < views; v++) for (let i = 0; i < many[v]; i++) { const q = v * MESHES + who[v * MESHES + i]; at[q] = to; out[MOVED + q] = to << 20; to += often[q]; } for (let i = 0; i < n; i++) out[at[pairs[i * 2]]++] = pairs[i * 2 + 1];
      if (HEAD + count > out.length) { const more = new Uint32Array((HEAD + Math.ceil(count * 1.4) + 1023) & ~1023); more.set(out.subarray(0, HEAD)); out = more; }
    },
    stand(view, mesh, ids, from, count) { const q = MOVED + view * MESHES + mesh; if (!(out[q] & 0xfffff)) out[q] |= HEAD + used; for (let i = 0; i < count; i++) out[HEAD + used++] = ids[from + i]; },
    send() { const grown = out.length > room; if (grown) { table.destroy(); table = numbers(g, 'lists', room = out.length, true); } g.queue.writeBuffer(table, 0, out.buffer, 0, (HEAD + used) * 4); return grown; },
  };
}

/** Pieces on their way to one call: how many corners each has, the byte of the index buffer where it begins, how often it is drawn. */
export interface Batch { n: number; corners: Int32Array; bytes: Int32Array; times: Int32Array }
export const batch = (room = 64): Batch => ({ n: 0, corners: new Int32Array(room), bytes: new Int32Array(room), times: new Int32Array(room) });
export function piece(b: Batch, corners: number, first: number, times: number): void {
  const i = b.n++; if (i >= b.corners.length) for (const k of ['corners', 'bytes', 'times'] as const) { const more = new Int32Array(b[k].length * 2); more.set(b[k]); b[k] = more; } b.corners[i] = corners; b.bytes[i] = first * 4; b.times[i] = times;
}
/** Draws them with what is set, and forgets them. */
export function release(p: GPURenderPassEncoder, b: Batch): void { p.drawIndexedIndirect(b as unknown as GPUBuffer, 0); b.n = 0; }
