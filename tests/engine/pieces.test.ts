/** Many draws with one call: who owns which corner, the lists of a picture, pictures in layers, grass in rectangles (src/engine/gl/pieces.ts, draws.ts, shelf.ts, grass.ts). */
import { existsSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it, vi } from 'vitest';
import type { Cull } from '../../src/engine/gl/cull.ts';
import { createGl } from '../../src/engine/gl/device.ts';
import { createDraws } from '../../src/engine/gl/draws.ts';
import { blocks } from '../../src/engine/gl/grass.ts';
import { type Batch, BONED, MATERIALS, MESHES, MOVED, PAGE, batch, createBook, createLists, piece } from '../../src/engine/gl/pieces.ts';
import { layersFor, shelvesOf } from '../../src/engine/gl/shelf.ts';
import { rng } from '../../src/engine/math.ts';
import type { Library, Lod, Material, Prim } from '../../src/engine/models.ts';
import { ALL_EXTENSIONS, assets, bench, canServe, fakeGl, serve } from './webgl.ts';

const open = (extensions?: readonly string[]) => { const f = fakeGl(extensions), g = createGl({ getContext: () => f.gl, addEventListener() { /* never lost */ } } as unknown as HTMLCanvasElement, m => { throw new Error(m); })!; return { f, g }; };
/** What a table holds that shaders read next. */
const held = (b: GPUBuffer) => { const t = b as unknown as { table: { px: Uint32Array }[]; now: number }; return t.table[t.now].px; };

describe('the book of corners', () => {
  it('gives every level of a model pages of its own, and says of each corner whose it is', () => {
    const { g } = open(), book = createBook(g, ['uniform', 'tex', 'tex', 'tex']), rnd = rng(5), all: { first: number; count: number; boned: boolean; mesh: number; mat: number; part: number }[] = []; let n = 0, b = 0;
    for (let i = 0; i < 200; i++) { const mesh = book.mesh(), boned = rnd() < 0.2; expect(mesh).toBe(i); for (let part = 0; part < 1 + rnd() * 5; part++) { const count = 1 + Math.floor(rnd() * 400), first = boned ? b : n, mat = Math.floor(rnd() * MATERIALS); expect(first % (1 << PAGE)).toBe(0); book.mark(first, count, boned, mesh, mat, part); all.push({ first, count, boned, mesh, mat, part }); if (boned) b = book.next(b + count); else n = book.next(n + count); } if (i % 60 === 7) book.flush(); }
    book.flush(); const pages = held(book.pages); for (const x of all) for (const c of [x.first, x.first + (x.count >> 1), x.first + x.count - 1]) { const p = pages[(x.boned ? BONED : 0) + (c >> PAGE)]; expect([p & 0xffff, (p >>> 16) & 1023, p >>> 26]).toEqual([x.mesh, x.mat, x.part]); }
    expect(book.next(0)).toBe(0); expect(book.next(1)).toBe(1 << PAGE); expect(() => book.mark(BONED << PAGE, 1, false, 0, 0, 0)).toThrow(/too many/); for (let i = 200; i < MESHES; i++) book.mesh(); expect(() => book.mesh()).toThrow(/meshes/);
  });
  it('binds materials whose pictures lie in the same textures only once, and does not ask for pictures that are missing', () => {
    const { g } = open(), book = createBook(g, ['uniform', 'tex', 'tex', 'tex']), tex = (n: number) => Array.from({ length: n }, () => g.device.createTexture({ size: [4, 4, 4], format: 'rgba8unorm', usage: 4 })), [a, b, c, d] = tex(4), at = (t: GPUTexture, layer: number) => ({ tex: t, layer }), num = () => new Float32Array(16);
    const one = book.material(num(), at(a, 0), at(b, 1), at(c, 2)), m = num(), two = book.material(m, at(a, 3), at(b, 0), at(c, 1)); expect(two.group).toBe(one.group); expect([one.number, two.number]).toEqual([0, 1]); expect([m[12], m[13]]).toEqual([3 + 0 * 256 + 1 * 65536, 0]);
    const bare = num(), three = book.material(bare, at(a, 1), null, null); expect(three.group).toBe(one.group); expect(bare[13]).toBe(1); expect(book.material(num(), at(d, 0), at(b, 2), at(c, 3)).group).not.toBe(one.group);
    for (let i = 4; i < MATERIALS; i++) book.material(num(), at(a, 0), null, null); const next = book.material(num(), at(a, 0), at(b, 1), at(c, 2)); expect(next.number).toBe(MATERIALS); expect(next.group).not.toBe(one.group);          // another buffer of numbers
  });
});

describe('the lists of a picture', () => {
  it('lead from mesh, view and turn to the right thing, also when they outgrow their table', () => {
    const { g } = open(), lists = createLists(g, 3, 512), rnd = rng(9); let grown = 0;
    for (const still of [300, 5000, 90000, 40, 200000]) {
      const want = new Map<string, number[]>(); lists.begin(); for (let i = 0; i < 400; i++) for (let v = 0; v < 3; v++) if (rnd() < 0.7) { const mesh = Math.floor(rnd() ** 2 * 60), k = `m ${v} ${mesh}`; lists.move(v, mesh, i); want.set(k, [...want.get(k) ?? [], i]); }
      const ids = Uint32Array.from({ length: still + 77 }, () => Math.floor(rnd() * 2 ** 29)), starts: [number, number, number, number][] = []; for (let at = 0; at < still;) { const v = Math.floor(rnd() * 3), mesh = Math.floor(rnd() * MESHES); if (starts.some(s => s[0] === v && s[1] === mesh)) break; const n = Math.min(still - at, 1 + Math.floor(rnd() * still / 9)); starts.push([v, mesh, at, n]); at += n; }
      lists.rest(still); for (const [v, mesh, at, n] of starts) { lists.stand(v, mesh, ids, at, n >> 1); lists.stand(v, mesh, ids, at + (n >> 1), n - (n >> 1)); } const was = lists.table; if (lists.send()) grown++; else expect(lists.table).toBe(was); const px = held(lists.table), place = (v: number, mesh: number) => px[MOVED + v * MESHES + mesh];
      for (const [k, list] of want) { const [, v, mesh] = k.split(' ').map(Number); expect(lists.times(v, mesh)).toBe(list.length); expect([...px.subarray(place(v, mesh) >>> 20, (place(v, mesh) >>> 20) + list.length)]).toEqual(list); } expect([0, 1, 2].map(v => lists.meshes(v))).toEqual([0, 1, 2].map(v => [...want.keys()].filter(k => k.startsWith(`m ${v} `)).length));
      for (const [v, mesh, at, n] of starts) { const from = place(v, mesh) & 0xfffff; for (const i of [0, n >> 1, n - 1]) expect(px[from + i]).toBe(ids[at + i]); }
    } expect(grown).toBe(2);
  });
  it('go over in one piece', () => { const { f, g } = open(), lists = createLists(g, 3, 512); f.reset(); lists.begin(); lists.move(1, 7, 3); lists.rest(6100); lists.stand(0, 5, new Uint32Array(8000), 70, 6100); lists.send(); expect(f.calls.get('texSubImage2D')).toBe(1); });
  it('make room for more pieces than they thought of', () => { const b = batch(2); for (let i = 0; i < 9; i++) piece(b, i * 3, i * 100, i); expect(b.n).toBe(9); expect([...b.corners.subarray(0, 9)]).toEqual([0, 3, 6, 9, 12, 15, 18, 21, 24]); expect(b.bytes[8]).toBe(3200); expect(b.times[8]).toBe(8); });
});

describe('what is drawn', () => {
  it('may be shared by several levels, and a level may throw the shadow of another one', () => {
    const { g } = open(), mat = (name: string) => ({ name, group: { name }, cutout: false, twoSided: false, glass: false, rock: false, order: 1, number: 1, tex: [{}, {}, {}] }) as unknown as Material, skin = mat('skin'), wood = mat('wood'), part = (mesh: number, first: number, m = wood): Prim => ({ first, count: 30 + mesh, base: 0, mat: m, mesh, part: 0 }), none = {} as GPUBuffer;
    const draws = createDraws(g, { vertices: () => none, skins: () => none, indices: () => none } as unknown as Library, 3, 16, (kind, _, shadow) => `${kind} ${shadow}` as unknown as GPURenderPipeline);
    // two kinds that stand still: one whose three levels throw the shadow of one body, one whose far level is the near one once more
    const [a0, a1, a2, body, b0] = [0, 1, 2, 3, 4].map(m => part(m, m * 300)), view = (v: number, own: Prim[][]) => own.flatMap((l, kind) => l.map((prim, i) => ({ prim, list: kind * 12 + v * 4 + i }))), shadow = [[body, body, body], [b0, b0]];
    draws.settle([view(0, [[a0, a1, a2], [b0, b0]]), view(1, shadow), view(2, shadow)], []); const count = new Uint32Array(24), start = new Uint32Array(24), ids: number[] = [], fill = (l: number, ...own: number[]) => { start[l] = ids.length; count[l] = own.length; ids.push(...own); };
    fill(0, 1, 2, 3); fill(2, 4); fill(4, 1, 2); fill(5, 7); fill(6, 4, 5, 6); fill(12, 20, 21); fill(13, 21 | 1 << 28, 22); fill(17, 20); const cull = { ids: Uint32Array.from(ids), used: ids.length, start, count, run() {}, hide() {}, see() {} } as Cull;
    // somebody with bones at two levels, of which the near one throws the shadow of the far one, all parts of it in one, and that one the shadow of a third
    const s0 = part(5, 0, skin), s1 = part(6, 300, skin), shirt = { ...part(6, 336), count: 12, part: 1 }, both = { ...s1, count: 48 }, s2 = part(7, 600, skin), near: Lod = { prims: [s0], casts: [both], tris: 0 }, far: Lod = { prims: [s1, shirt], casts: [s2], tris: 0 }, planes = new Float32Array(24).fill(0).map((_, i) => (i % 4 === 3 ? 1 : 0)), box = Float32Array.of(0.01, 0, 0, 0, 0, 0.01, 0, 0, 0, 0, 0.01, 0, 0, 0, 0, 1);
    draws.begin(); draws.add(near, near, 40, true, [0, 0, 0], 1); draws.add(far, far, 50, true, [0, 0, 0], 1); draws.add(near, null, 60, true, [0, 0, 0], 1); draws.add(null, near, 70, true, [0, 0, 0], 1); draws.add(near, near, 80, true, [900, 0, 0], 1); draws.prepare(cull, planes, [box, box]);
    const px = held(draws.table), drawn = (v: number) => { let how = ''; const out: Record<string, number[]> = {}, all = [s0, s1, shirt, both, s2, a0, a1, a2, body, b0]; draws.draw({ setPipeline(x: string) { how = x; }, setBindGroup() {}, setVertexBuffer() {}, setIndexBuffer() {}, drawIndexedIndirect(b: Batch) {
      for (let i = 0; i < b.n; i++) { const p = all.find(x => x.count === b.corners[i])!, at = px[MOVED + v * MESHES + p.mesh!], from = how.startsWith('inst') ? at & 0xfffff : at >>> 20; expect(b.bytes[i]).toBe(p.first * 4); expect(out[`${how} ${p.count}`]).toBeUndefined(); out[`${how} ${p.count}`] = [...px.subarray(from, from + b.times[i])]; }
    } } as unknown as GPURenderPassEncoder, v); return out; };
    expect(drawn(0)).toEqual({ 'skin false 35': [40, 60, 80], 'skin false 36': [50], 'skin false 12': [50], 'inst false 30': [1, 2, 3], 'inst false 32': [4], 'inst false 34': [20, 21, 21 | 1 << 28, 22] });
    expect(drawn(1)).toEqual({ 'skin true 48': [40, 70], 'skin true 37': [50], 'inst true 33': [1, 2, 7, 4, 5, 6], 'inst true 34': [20] });
  });
});

describe('pictures on shelves', () => {
  it('share a texture when they have the same size and format, each in a layer of its own', () => {
    const { f, g } = open(), shelves = shelvesOf(g), picture = (w: number, h: number, format: GPUTextureFormat) => g.device.createTexture({ size: [w, h], format, usage: 4, mipLevelCount: 1 + Math.log2(Math.max(w, h)) }), n = layersFor(64 * 64 * 4 * 1.33, false), all = Array.from({ length: n + 1 }, () => shelves.put(picture(64, 64, 'rgba8unorm'), false, false, 'x'));
    expect(new Set(all.slice(0, n).map(p => p.tex)).size).toBe(1); expect(all.slice(0, n).map(p => p.layer)).toEqual(Array.from({ length: n }, (_, i) => i)); expect(all[n].tex).not.toBe(all[0].tex); expect(all[n].layer).toBe(0);
    for (const other of [picture(64, 32, 'rgba8unorm'), picture(64, 64, 'rgba8unorm-srgb')]) { const p = shelves.put(other, false, false, 'y'); expect(p.tex).not.toBe(all[n].tex); expect(p.layer).toBe(0); }
    // every level of every picture has been copied, and what it came from is gone
    f.reset(); shelves.put(picture(64, 64, 'rgba8unorm'), false, false, 'z'); expect(f.calls.get('copyTexSubImage3D')).toBe(7); expect(f.calls.get('deleteTexture')).toBe(1);
  });
  it('do not leave much room empty', () => { for (const [side, bytes, packed] of [[1024, 1, true], [512, 1, true], [256, 1, true], [512, 4, false], [256, 4, false]] as const) { const each = side * side * bytes * 1.33, n = layersFor(each, packed); expect(n).toBeGreaterThan(1); expect(n * each).toBeLessThan(6e6); } expect(layersFor(512 * 512 * 1.33, true)).toBe(16); });
});

describe('grass on its way to the card', () => {
  it('goes in few rectangles that hold every tile, whatever has been planted', () => {
    const tile = (r: number, x: number, y: number) => r * 256 + y * 16 + x, line = (r: number, x: number) => Array.from({ length: 16 }, (_, y) => tile(r, x, y)); expect(blocks([])).toEqual([]); expect(blocks(line(2, 5))).toEqual([[2, 5, 0, 1, 16]]); expect(blocks(Array.from({ length: 16 }, (_, x) => tile(1, x, 9)))).toEqual([[1, 0, 9, 16, 1]]); expect(blocks([...line(0, 3), ...line(0, 4), ...line(1, 3)])).toEqual([[0, 3, 0, 2, 16], [1, 3, 0, 1, 16]]);
    const rnd = rng(3); for (let k = 0; k < 60; k++) { const due = Array.from({ length: Math.floor(rnd() * 120) }, () => Math.floor(rnd() * 1024)), got = blocks(due), inside = new Set(got.flatMap(([r, x, y, w, h]) => { expect(x + w <= 16 && y + h <= 16 && r < 4).toBe(true); return Array.from({ length: w * h }, (_, i) => tile(r, x + i % w, y + Math.floor(i / w))); })); expect(due.filter(t => !inside.has(t))).toEqual([]); expect(got.length).toBeLessThan(45); } expect(blocks(Array.from({ length: 300 }, () => Math.floor(rnd() * 1024))).length).toBe(4);
  });
});

describe('many draws with one call', () => {
  it('are left to the browser only after a trial has gone well', () => {
    expect(open().g.gl!.many).toBe(true); expect(open(ALL_EXTENSIONS.filter(x => x !== 'WEBGL_multi_draw')).g.gl!.many).toBe(false);
    // a driver that draws too much or too little: the trial comes back with a black point
    const f = fakeGl(), said = vi.spyOn(console, 'warn').mockImplementation(() => { /* it says so */ }), bad = new Proxy(f.gl, { get: (t, k) => (k === 'readPixels' ? (...a: unknown[]) => { (a[6] as Uint8Array).fill(255).fill(0, 0, 3); } : t[k as keyof WebGL2RenderingContext]) });
    const g = createGl({ getContext: () => bad, addEventListener() { /* never lost */ } } as unknown as HTMLCanvasElement, () => { /* nothing goes wrong */ })!; expect(g.gl!.many).toBe(false); expect(said).toHaveBeenCalledTimes(1); said.mockRestore();
  });
});

describe.skipIf(!canServe || !existsSync(join(assets, 'models/ufo.glb')))('the room for corners', () => {
  it('is enough for every model there is: nothing is made anew and copied while somebody rides', async () => {
    const all = readdirSync(join(assets, 'models')).map(f => f.replace('.glb', '')), b = await bench(all, undefined, 1), done = serve(all), { lib, scene } = b.engine.shared, was = [lib.vertices(), lib.skins(), lib.indices()]; let ready = false;
    try { void b.engine.enrich().then(() => { ready = true; }); for (let n = 0; !ready && n < 100000; n++) { b.frame(300 + n * 0.1, n === 0); await new Promise(ok => setTimeout(ok)); } } finally { done(); }
    expect(ready).toBe(true); expect(scene.instances.names.length).toBeGreaterThan(100); expect([lib.vertices(), lib.skins(), lib.indices()].map((x, i) => x === was[i])).toEqual([true, true, true]); expect(b.errors).toEqual([]); b.engine.destroy();
  }, 60000);
});
