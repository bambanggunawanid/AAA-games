/** The assets of the Android app: smaller, but nothing in them is different where the light way looks. */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import sharp from 'sharp';
import { describe, expect, it } from 'vitest';
import { parseGltf, type Files } from '../../src/engine/files.ts';
import { qualityFor } from '../../src/engine/quality.ts';
// @ts-expect-error plain script without types
import { landPicture, modelPicture, shrink, step } from '../../tools/build-phone.mjs';
// @ts-expect-error plain script without types
import { makeGlb, openGlb, pack } from '../../tools/pack-models.mjs';

const root = join(import.meta.dirname, '../..'), of = (b: Buffer): Files => ({ has: () => true, url: p => p, progress: () => 1, json: async () => ({}) as never, bytes: async () => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer });

describe('the phone pack', () => {
  for (const name of ['board', 'rider_a']) it(`${name} is read back exactly, corner by corner`, async () => {
    const make = () => pack(openGlb(readFileSync(join(root, `public/assets/models/${name}.glb`)))), plain = await make(), stepped = step(await make()), a = await parseGltf(of(makeGlb(plain.j, plain.bin)), 'x.glb'), b = await parseGltf(of(makeGlb(stepped.j, stepped.bin)), 'x.glb');
    expect(stepped.j.accessors.filter((x: any) => x.extras?.dk_d).length).toBeGreaterThan(5); expect(stepped.bin.length).toBe(plain.bin.length);
    a.meshes.forEach((m, i) => m.prims.forEach((p, k) => { const q = b.meshes[i].prims[k]; expect(q.indices).toEqual(p.indices); for (const key of Object.keys(p.attrs)) { const x = p.attrs[key], y = q.attrs[key]; expect(y.data.constructor).toBe(x.data.constructor); expect(Buffer.compare(Buffer.from(x.data.buffer, x.data.byteOffset, x.data.byteLength), Buffer.from(y.data.buffer, y.data.byteOffset, y.data.byteLength)), `${m.name} ${key}`).toBe(0); } }));
  });

  it('takes steps over the whole range of a number, forwards and backwards', async () => {
    const seen = async (list: number[][], componentType: number, A: any) => {
      const d = A.from(list.flat()), n = list[0].length, bin = Buffer.from(d.buffer), type = ['SCALAR', 'VEC2', 'VEC3', 'VEC4'][n - 1], many = Buffer.concat(Array(400).fill(bin)), count = list.length * 400;
      const g = step({ j: { accessors: [{ bufferView: 0, componentType, count, type }], bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: many.length }], meshes: [{ primitives: [{ attributes: { POSITION: 0 } }] }] }, bin: Buffer.from(many) }); return [g.j.accessors[0].extras?.dk_d, Buffer.from(Buffer.from(new Uint8Array((await parseGltf(of(makeGlb(g.j, g.bin)), 'x.glb')).meshes[0].prims[0].attrs.POSITION.data.buffer))).compare(many)];
    };
    // far jumps wrap around
    for (const [t, A, lo, hi] of [[5123, Uint16Array, 0, 65535], [5122, Int16Array, -32768, 32767], [5121, Uint8Array, 0, 255], [5120, Int8Array, -128, 127]] as const) { const rows = Array.from({ length: 300 }, (_, i) => [lo + i % (hi - lo), i % 2 ? lo : hi, hi - (i * 7) % (hi - lo)]), [, same] = await seen(rows, t, A); expect(same, A.name).toBe(0); }
  });

  it('is told the sizes of pictures that the engine uses', () => {
    const engine = readFileSync(join(root, 'src/engine/engine.ts'), 'utf8'), models = readFileSync(join(root, 'src/engine/models.ts'), 'utf8'), low = qualityFor('low', '', true).maxTexture;
    // if one of these has changed, modelPicture() and landPicture() in tools/build-phone.mjs have to change as well
    expect(engine).toContain('const person = /^(rider|alien)/.test(m); return { maxTexture: '); expect(engine).toMatch(/maxTexture: (half \* \()?g\.pack \? q\.maxTexture :/);          // smaller than that is fine as well
    expect(engine).toContain('fine: lite && person ? /shirt|skin/ : undefined'); expect(models).toContain("fine && (kind === 'data' || !fine.test(m!.name)) ? max / 2 : max");
    expect([modelPicture('oak_a', 'bark', 'data'), modelPicture('rider_c', 'shirt', 'base'), modelPicture('alien_a', 'skin', 'normal'), modelPicture('rider_a', 'pants', 'base'), modelPicture('rider_a', 'shirt', 'data')]).toEqual([low, low, low, low / 2, low / 2]);
    expect(engine).toContain('const picture = async (path: string, most = 1024)'); expect(engine).toContain('picture(`tex/${n}_${s}`, 512)'); expect(engine).toContain("picture('world/clouds.jpg', 2048)"); expect(['asphalt_n.jpg', 'cracks.webp', 'clouds.jpg', 'sand_a.webp'].map(landPicture)).toEqual([1024, 1024, 2048, 512]);
  });

  it('keeps the colour where a mask is zero, and the edges of leaves without a dark rim', async () => {
    const w = 64, mask = Buffer.alloc(w * w * 4), leaf = Buffer.alloc(w * w * 4); for (let i = 0; i < w * w; i++) { const x = i % w; mask.set([200, 60, 40, x < 32 ? 0 : 255], i * 4); leaf.set(x % 2 ? [60, 160, 40, 255] : [0, 0, 0, 0], i * 4); }
    const webp = (b: Buffer) => sharp(b, { raw: { width: w, height: w, channels: 4 } }).webp({ lossless: true, exact: true }).toBuffer(), read = async (b: Buffer) => sharp(b).raw().toBuffer({ resolveWithObject: true });
    const m = await read(await shrink(await webp(mask), 'image/webp', 'base', 32)); expect([m.info.width, m.info.height]).toEqual([32, 32]); for (const x of [4, 28]) for (const [c, want] of [200, 60, 40].entries()) expect(Math.abs(m.data[(8 * 32 + x) * 4 + c] - want)).toBeLessThan(9); expect(m.data[(8 * 32 + 4) * 4 + 3]).toBeLessThan(6);
    const l = await read(await shrink(await webp(leaf), 'image/webp', 'base', 32, true)), at = (8 * 32 + 16) * 4; expect(Math.abs(l.data[at + 1] - 160)).toBeLessThan(12); expect(Math.abs(l.data[at + 3] - 128)).toBeLessThan(8);
  });
});
