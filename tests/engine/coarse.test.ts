/** What tools/bake-coarse.mjs has made for the light way: it fits the models as they are now, it is as rough as it says, and it survives packing. */
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { beforeAll, describe, expect, it } from 'vitest';
import { type Coarse, lightened, readCoarse, walk } from '../../src/engine/coarse.ts';
import { type Files, type Gltf, decodePng, parseGltf } from '../../src/engine/files.ts';
// @ts-expect-error plain script without types
import { apart, encode, files, follow, lookMiss, measure, sumOf, unlike, visible } from '../../tools/bake-coarse.mjs';
// @ts-expect-error plain script without types
import { makeGlb, openGlb, pack } from '../../tools/pack-models.mjs';

const assets = join(import.meta.dirname, '../../public/assets'), there = existsSync(join(assets, 'world/coarse.png')), read = (p: string) => readFileSync(join(assets, p)), plain = (b: Uint8Array) => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
const page = { bytes: async (p: string) => plain(read(p)) } as unknown as Files, HINT = 'a model has changed: run node tools/bake-coarse.mjs', of = async (b: Uint8Array): Promise<Coarse> => readCoarse(await decodePng(plain(b)))!;
const tris = (g: Gltf, n: string) => g.meshes[g.nodes.find(x => x.name === n)?.mesh ?? -1]?.prims.reduce((a, p) => a + p.indices.length / 3, 0) ?? 0;
/** Triangles of a node as places, one after the other. */
const places = (g: Gltf, n: string) => { const P: number[] = []; for (const { attrs, indices } of g.meshes[g.nodes.find(x => x.name === n)!.mesh].prims) for (const i of indices) P.push(...attrs.POSITION.data.slice(i * 3, i * 3 + 3)); return { P: Float32Array.from(P), I: Uint32Array.from({ length: P.length / 3 }, (_, i) => i) }; };
const reach = ({ P }: { P: Float32Array }) => [0, 1, 2].map(a => { let lo = 1e9, hi = -1e9; for (let i = a; i < P.length; i += 3) { lo = Math.min(lo, P[i]); hi = Math.max(hi, P[i]); } return [lo, hi]; });

describe('lists of triangles', () => {
  it('come back as they were written, whatever the steps between their corners', async () => {
    const lists = [[0, 1, 2, 2, 1, 70000, 5, 4, 3], [900, 0, 899]], c = await of(await encode({ f: { sum: 'x', prims: { a: [[70001, 3]], b: [[1000, 1]] }, models: { m: { miss: [0.1], levels: [[{ node: 'a', prim: 0, list: lists[0] }, { node: 'b', prim: 0, list: null }], [{ node: 'b', prim: 0, move: [1, 2, 3], list: lists[1] }]] } } } }));
    const m = c.files.f.models.m; const [[a, b], [d]] = m.levels; expect(a.slice(0, 3)).toEqual(['a', 0, 3]); expect(b).toEqual(['b', 0, 0, 0]); expect(d[4]).toEqual([1, 2, 3]); expect([...walk(c.steps, a[3], 3)]).toEqual(lists[0]); expect([...walk(c.steps, d[3], 1)]).toEqual(lists[1]); expect(Object.keys(c.files.f.prims)).toEqual(['a', 'b']);
  });
});

describe('what a level may look like', () => {
  /** A wall of 4 m that is painted red, with a white frame of 20 cm around it. `slip`: its picture has been moved. */
  const wall = (slip: number, tint = 1) => {
    const n = 40, data = new Uint8Array(n * n * 3); for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) data.set(x < 2 || y < 2 || x > 37 || y > 37 ? [240, 240, 240] : [140, 30, 20], (y * n + x) * 3); const base = { data, w: n, h: n }, P = Float32Array.of(-2, 0, 0, 2, 0, 0, 2, 4, 0, -2, 4, 0);
    return { n: 4, P, N: Float32Array.from({ length: 12 }, (_, i) => (i % 3 === 2 ? 1 : 0)), T: Float32Array.of(slip, 0, 0.999, 0, 0.999, 0.999, slip, 0.999), C: new Float32Array(12).fill(tint), I: Uint32Array.of(0, 1, 2, 0, 2, 3), parts: [{ node: 'w', prim: 0, first: 0, end: 4, mat: 0 }], paint: [{ base, orm: null, factor: [1, 1, 1] }] };
  }, look = (a: ReturnType<typeof wall>) => { const was = visible(wall(0), 50); return { e: unlike(was, visible(a, 50, was)) as number[], R: was.R as number }; };
  it('is the same colour everywhere from the first metre on, or it is only taken from where that melts into one pixel', () => {
    const same = look(wall(0)); expect(Math.max(...same.e)).toBe(0); expect(lookMiss(same.e, same.R)).toBe(0); const dark = look(wall(0, 0.3)); expect(Math.min(...dark.e.slice(0, 4))).toBeGreaterThan(0.8); expect(lookMiss(dark.e, dark.R)).toBeGreaterThan(1);
    const bare = look(wall(0.3)); expect(bare.e[0]).toBeGreaterThan(0.05); expect(bare.e[0]).toBeLessThan(0.5);          // without the frame on one side
  });
  it('is what the file has always shown from there on', () => { const today = [{ from: 0, look: [0, 0, 0, 0, 0, 0] }, { from: 0.5, look: [0.3, 0.3, 0.3, 0.3, 0.3, 0.3] }], e = [0.25, 0.25, 0.25, 0.25, 0.25, 0.25]; expect(lookMiss(e, 4)).toBeGreaterThan(1); expect(lookMiss(e, 4, today)).toBeCloseTo(0.5, 0); expect(lookMiss([0.32, 0.32, 0.32, 0.32, 0.32, 0.32], 4, today)).toBeGreaterThan(1); });
});

describe.skipIf(!there)('levels for the light way', () => {
  let c: Coarse; const open = new Map<string, Gltf>(), light = async (f: string) => { let g = open.get(f); if (!g) open.set(f, g = await parseGltf(page, `models/${f}.glb`)); return { own: g, g: lightened(g, c.files[f], c.steps), models: c.files[f].models }; }; beforeAll(async () => { c = await of(read('world/coarse.png')); });

  it('are made of the models as they are now, all of them', () => { const now = Object.fromEntries((files() as string[]).map(f => [f, sumOf(openGlb(read(`models/${f}.glb`)))])); for (const [f, s] of Object.entries(c.files)) expect(s.sum, `${f}: ${HINT}`).toBe(now[f]); for (const f of ['rider_a', 'rider_f', 'wagon', 'van', 'pickup', 'board', 'rocks', 'props', 'places', 'oak_a', 'trees2', 'grass']) expect(Object.keys(c.files)).toContain(f); });
  it('get coarser one after the other without losing a part of the model', async () => {
    let seen = 0; for (const f of ['rider_c', 'alien_a', 'wagon', 'props', 'rocks', 'board', 'oak_a', 'places', 'gear']) {
      const { own, g, models } = await light(f); for (const [name, m] of Object.entries(models)) {
        const node = (l: number) => (g.nodes.some(n => n.name === `${name}_LOD${l}`) ? `${name}_LOD${l}` : name.slice(name.indexOf('/') + 1)), full = own.nodes.find(n => n.name === `${name.replace('_near', '')}_LOD0`)?.name ?? name.slice(name.indexOf('/') + 1), was = reach(places(own, full)), size = Math.hypot(...was.map(([a, b]) => b - a)); let last = Infinity;
        for (let l = 0; l < m.levels.length; l++) { const n = tris(g, node(l)), now = reach(places(g, node(l))); expect(n, node(l)).toBeLessThan(last * 0.99); last = n; if (m.miss) { if (l) expect(m.miss[l]).toBeGreaterThanOrEqual(m.miss[l - 1]); now.forEach((r, a) => r.forEach((x, k) => expect(Math.abs(x - was[a][k]), `${node(l)} at its ends`).toBeLessThan(Math.max(0.2, size * 0.2)))); } seen++; }
        expect(g.nodes.filter(n => n.mesh >= 0 && new RegExp(`^${name}_LOD\\d$`).test(n.name)).length).toBeLessThanOrEqual(m.levels.length);
        if (m.cast) { expect(tris(g, `${name}_CAST`), name).toBeLessThan(1500); expect(g.meshes[g.nodes.find(n => n.name === `${name}_CAST`)!.mesh].prims.every(p => p.attrs.POSITION.count > 0)).toBe(true); }
      }
    } expect(seen).toBeGreaterThan(70);
  });
  it('are no rougher than they say', async () => {
    let seen = 0; for (const [f, name] of [['props', 'haybale'], ['places', 'barn'], ['wagon', 'wagon'], ['rider_a', 'rider_a'], ['rider_b', 'rider_b']]) { const { own, g, models } = await light(f), finest = measure(places(own, `${name}_LOD0`)), { miss, levels } = models[name]; for (const [l, pieces] of levels.entries()) if (pieces.some(p => p[2])) { const d = apart(finest, places(g, `${name}_LOD${l}`)); expect(d, `${name} level ${l}`).toBeLessThan(miss![l] * 1.4 + 0.002); seen++; } } expect(seen).toBeGreaterThan(8);
  });
  it('leave out what a phone never draws: the finest level of people and cars', async () => {
    for (const f of ['rider_a', 'rider_c', 'rider_d', 'alien_b', 'wagon', 'van', 'pickup']) { const { own, g } = await light(f), most = Math.max(...g.nodes.map(n => tris(g, n.name))); expect(most, f).toBeLessThan(13000); expect(Math.max(...own.nodes.map(n => tris(own, n.name)))).toBeGreaterThan(16000); expect(g.nodes.slice(0, own.nodes.length).map(n => n.name)).toEqual(own.nodes.map(n => n.name)); }
    const { g, own } = await light('oak_a'), cut = (x: Gltf, n: string) => x.meshes[x.nodes.find(y => y.name === n)!.mesh].prims.filter(p => x.materials[p.material].cutout).map(p => p.indices.length); expect(cut(g, 'oak_a_LOD0'), 'the leaves of a tree stay as they are').toEqual(cut(own, 'oak_a_LOD0')); expect(tris(g, 'oak_a_LOD0')).toBeLessThan(tris(own, 'oak_a_LOD0'));
  });
  it('do not take a file that has changed since', async () => { const { own } = await light('rocks'), s = structuredClone(c.files.rocks); s.prims[Object.keys(s.prims)[0]][0][0]++; expect(() => lightened(own, s, c.steps)).toThrow(/bake-coarse/); });
  it('are the same when the models have been packed, which sorts their corners', async () => {
    const small = await of(await follow(read('world/coarse.png'), (f: string) => openGlb(read(`models/${f}.glb`)))); for (const f of ['props', 'board']) {
      const p = await pack(openGlb(read(`models/${f}.glb`))), packed = await parseGltf({ bytes: async () => plain(makeGlb(p.j, p.bin)) } as unknown as Files, 'x.glb'), g = lightened(packed, small.files[f], small.steps), { g: before } = await light(f);
      const lists = Object.entries(c.files[f].models).flatMap(([name, m]) => [...m.levels.map((x, l) => [x, `${name}_LOD${l}`] as const), ...(m.cast ? [[m.cast, `${name}_CAST`] as const] : [])]).filter(([x, n]) => x.every(p => p[2]) && !n.includes('/')).map(([, n]) => n); expect(lists.length).toBeGreaterThan(5); for (const n of lists) { const a = places(g, n), b = places(before, n); expect(a.P.length, n).toBe(b.P.length); let far = 0; for (let i = 0; i < a.P.length; i++) far = Math.max(far, Math.abs(a.P[i] - b.P[i])); expect(far, n).toBeLessThan(0.0005); }
    }
  }, 60000);
});
