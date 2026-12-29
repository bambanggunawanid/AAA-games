import { spawnSync } from 'node:child_process';
import { cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { parseGltf, toFloat, type Files, type GPrim } from '../../src/engine/files.ts';
// @ts-expect-error plain script without types
import { decode, encode } from '../../tools/bake-coarse.mjs';
// @ts-expect-error plain script without types
import { makeGlb, openGlb, pack } from '../../tools/pack-models.mjs';

const dir = join(import.meta.dirname, '../../public/assets/models'), list = existsSync(dir) ? readdirSync(dir).filter(f => /^(board|gull|grass|rider_a)\.glb$/.test(f)) : [];
const of = (b: Buffer): Files => ({ has: () => true, url: p => p, progress: () => 1, json: async () => ({}) as never, bytes: async () => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer });
/** Triangles as sets of corners, so that a new order of vertices and triangles does not matter. */
const area = (p: GPrim) => { const v = toFloat(p.attrs.POSITION), I = p.indices, c = [0, 0, 0]; let a = 0; for (let t = 0; t < I.length; t += 3) { const [i, j, k] = [I[t] * 3, I[t + 1] * 3, I[t + 2] * 3], e = [0, 1, 2].map(x => v[j + x] - v[i + x]), f = [0, 1, 2].map(x => v[k + x] - v[i + x]), n = Math.hypot(e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]) / 2; a += n; for (let x = 0; x < 3; x++) c[x] += (v[i + x] + v[j + x] + v[k + x]) / 3 * n; } return [a, ...c.map(x => x / (a || 1))]; };

describe('packed models', () => {
  for (const f of list) it(`${f} keeps its shape at less than half the geometry`, async () => {
    const raw = readFileSync(join(dir, f)), src = openGlb(raw), before = src.bin.length, done = await pack(src), a = await parseGltf(of(raw), 'x.glb'), b = await parseGltf(of(makeGlb(done.j, done.bin)), 'x.glb');
    expect(b.nodes).toEqual(a.nodes); expect(b.images.length).toBe(a.images.length); const pictures = (done.j.images ?? []).reduce((n: number, i: any) => n + done.j.bufferViews[i.bufferView].byteLength, 0); expect(done.bin.length - pictures).toBeLessThan((before - pictures) * 0.62);
    a.meshes.forEach((m, i) => m.prims.forEach((p, k) => {
      const q = b.meshes[i].prims[k], x = area(p), y = area(q), size = Math.sqrt(x[0]); expect(q.indices.length).toBe(p.indices.length); expect(Math.abs(y[0] / x[0] - 1)).toBeLessThan(0.004); for (let c = 1; c < 4; c++) expect(Math.abs(x[c] - y[c])).toBeLessThan(size * 0.001 + 1e-4);
      const n = q.attrs.NORMAL && toFloat(q.attrs.NORMAL); if (n) for (let v = 0; v < n.length; v += 3 * 97) expect(Math.hypot(n[v], n[v + 1], n[v + 2])).toBeCloseTo(1, 3);
      if (q.attrs.WEIGHTS_0) { const w = toFloat(q.attrs.WEIGHTS_0); for (let v = 0; v < w.length; v += 4 * 53) expect(w[v] + w[v + 1] + w[v + 2] + w[v + 3]).toBeCloseTo(1, 5); }
    }));
  });
});

describe('the packing program', () => {
  it.skipIf(!list.length || !existsSync(join(dir, '../world/coarse.png')))('runs to its end, also where there are lists of corners to put in order', async () => {
    const root = mkdtempSync(join(tmpdir(), 'dk-pack-')), all = await decode(readFileSync(join(dir, '../world/coarse.png'))), small = Object.keys(all).sort((a, b) => statSync(join(dir, `${a}.glb`)).size - statSync(join(dir, `${b}.glb`)).size)[0], had = join(dir, `${small}.glb`), to = join(root, `models/${small}.glb`), light = join(root, 'world/coarse.png');
    try {
      for (const d of ['models', 'tex', 'world']) mkdirSync(join(root, d)); cpSync(had, to); const before = await encode({ [small]: all[small] }); writeFileSync(light, before);
      const r = spawnSync(process.execPath, [join(import.meta.dirname, '../../tools/pack-models.mjs'), root], { encoding: 'utf8', timeout: 50000 }); expect(r.stderr).toBe(''); expect(r.status).toBe(0); expect(statSync(to).size).toBeLessThan(statSync(had).size); expect(readFileSync(light).equals(before)).toBe(false);
    } finally { rmSync(root, { recursive: true, force: true }); }
  }, 60000);
});
