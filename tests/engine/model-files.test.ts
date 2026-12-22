import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterAll, describe, expect, it } from 'vitest';
import { parseGltf, type Files } from '../../src/engine/files.ts';
// @ts-expect-error plain script without types
import { unpack } from '../../tools/unpack-glb.mjs';

const models = join(import.meta.dirname, '../../public/assets/models'), dir = mkdtempSync(join(tmpdir(), 'duskline-')); afterAll(() => rmSync(dir, { recursive: true, force: true }));
const from = (root: string): Files => ({ has: () => true, url: p => p, progress: () => 1, json: async p => JSON.parse(readFileSync(join(root, p), 'utf8')), bytes: async p => { const b = readFileSync(join(root, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer; } });

describe('models for hosted pages', () => {
  for (const name of ['board', 'rider_a']) it.skipIf(!existsSync(join(models, `${name}.glb`)))(`${name} holds the same geometry, bones and motion after unpacking`, async () => {
    unpack(join(models, `${name}.glb`), dir); const a = await parseGltf(from(models), `${name}.glb`), b = await parseGltf(from(dir), `${name}.gltf`);
    expect(b.nodes).toEqual(a.nodes); expect(b.materials).toEqual(a.materials); expect(b.images.length).toBe(a.images.length); expect(b.animations.map(x => [x.name, x.duration])).toEqual(a.animations.map(x => [x.name, x.duration]));
    a.meshes.forEach((m, i) => m.prims.forEach((p, k) => { const q = b.meshes[i].prims[k]; expect(Buffer.compare(Buffer.from(p.indices.buffer, p.indices.byteOffset, p.indices.byteLength), Buffer.from(q.indices.buffer, q.indices.byteOffset, q.indices.byteLength))).toBe(0); for (const key of Object.keys(p.attrs)) { const x = p.attrs[key].data, y = q.attrs[key].data; expect(y.length).toBe(x.length); let same = true; for (let j = 0; j < x.length && same; j++) same = x[j] === y[j]; expect(same, `${m.name} ${key}`).toBe(true); } }));
    const j = JSON.parse(readFileSync(join(dir, `${name}.gltf`), 'utf8')); for (const im of j.images ?? []) expect(existsSync(join(dir, im.uri))).toBe(true);
  });
});
