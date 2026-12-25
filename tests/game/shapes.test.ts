import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { beforeAll, describe, expect, it } from 'vitest';
import { decodePng, parseGltf, type Files, type Gltf } from '../../src/engine/files.ts';
import { quat, rng, type V3 } from '../../src/engine/math.ts';
import { NATURE, boxShapes, distanceTo, frameOf, probe, readNature, readShapes, type CarKind, type Shape, type Shapes } from '../../src/game/shapes.ts';

/** The baked shapes against the drawn cars: rays from outside find what can be seen, and there the distance has to be nothing. */
const assets = join(import.meta.dirname, '../../public/assets'), kinds: CarKind[] = ['wagon', 'van', 'pickup'], there = existsSync(join(assets, 'world/cars.png')) && kinds.every(k => existsSync(join(assets, `models/${k}.glb`)));
/** Aerials are thin and give way: they are no part of the shape. */
const aerial = (k: string, [x, y, z]: V3) => k === 'wagon' ? x < -0.8 && y > 0.95 && z > 0.9 && z < 1.4 : k === 'pickup' && x > 0.66 && y > 0.95 && z > 0.7 && z < 1.25;
const bytes = (p: string) => { const b = readFileSync(join(assets, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer; }, out = new Float64Array(3);
function triangles(g: Gltf, kind: string): Float32Array {
  const o: number[] = [];
  for (const n of g.nodes) if (n.mesh >= 0 && (n.name === `${kind}_LOD0` || n.name.startsWith('wheel_'))) for (const p of g.meshes[n.mesh].prims) {
    if (/leaves/.test(g.materials[p.material]?.name ?? '')) continue;
    const P = p.attrs.POSITION.data; for (const i of p.indices) o.push(P[i * 3] + n.t[0], P[i * 3 + 1] + n.t[1], P[i * 3 + 2] + n.t[2]);
  }
  return Float32Array.from(o);
}
/** The first of the triangles that a ray meets, as a distance along it. */
function first(T: Float32Array, p: V3, d: V3): number {
  let best = Infinity; for (let i = 0; i < T.length; i += 9) {
    const ax = T[i], ay = T[i + 1], az = T[i + 2], ux = T[i + 3] - ax, uy = T[i + 4] - ay, uz = T[i + 5] - az, vx = T[i + 6] - ax, vy = T[i + 7] - ay, vz = T[i + 8] - az, hx = d[1] * vz - d[2] * vy, hy = d[2] * vx - d[0] * vz,
      hz = d[0] * vy - d[1] * vx, a = ux * hx + uy * hy + uz * hz;
    if (Math.abs(a) < 1e-12) continue;
    const sx = p[0] - ax, sy = p[1] - ay, sz = p[2] - az, f = (sx * hx + sy * hy + sz * hz) / a; if (f < 0 || f > 1) continue;
    const qx = sy * uz - sz * uy, qy = sz * ux - sx * uz, qz = sx * uy - sy * ux, g = (d[0] * qx + d[1] * qy + d[2] * qz) / a; if (g < 0 || f + g > 1) continue; const t = (vx * qx + vy * qy + vz * qz) / a;
    if (t > 0 && t < best) best = t;
  } return best;
}

describe.skipIf(!there)('baked shapes of the cars', () => {
  let shapes: Shapes; const mesh = new Map<string, Float32Array>();
  beforeAll(async () => {
    shapes = readShapes(await decodePng(bytes('world/cars.png')))!; const files = { bytes: async (p: string) => bytes(p) } as unknown as Files; for (const k of kinds) mesh.set(k, triangles(await parseGltf(files, `models/${k}.glb`), k));
  });

  for (const k of kinds) it(`${k}: what can be seen of it lies on the outside`, () => {
    const T = mesh.get(k)!, s = shapes[k], r = rng(5); let n = 0, off = 0, deep = 0, out4 = 0; const worst: string[] = [];
    for (let i = 0; i < 1500; i++) {
      // from the sides, from ahead and behind, from above and at a slant
      const m = i % 5, a = r() * 2 - 1, b = r(), to: V3 = [a * 0.95, 0.35 + b * 1.4, (r() * 2 - 1) * 2.6],
        d: V3 = m === 0 ? [a < 0 ? 1 : -1, 0, 0] : m === 1 ? [0, 0, 1] : m === 2 ? [0, 0, -1] : m === 3 ? [0, -1, 0] : (v => { const l = Math.hypot(...v); return v.map(x => x / l) as V3; })([r() * 2 - 1, -0.6 * r(), r() * 2 - 1]),
        p = to.map((x, c) => x - d[c] * 8) as V3, t = first(T, p, d);
      if (!(t < 16)) continue;
      const q = p.map((x, c) => x + d[c] * t) as V3, e = probe(s, ...q, out); if (aerial(k, q)) continue; n++; if (q[1] < 0.3) continue;                      // below the sills the shape goes straight down to the road
      if (e > 0.015) { out4++; worst.push(`${q.map(x => x.toFixed(2))}: ${(e * 100).toFixed(1)}`); }
      if (Math.abs(e) > 0.04) { off++; if (e < -0.04) deep++; }
    }
    if (process.env.TELL) process.stderr.write(`  ${k}: ${n} places, ${(off / n * 100).toFixed(1)} % farther than 4 cm, all but ${off - deep} of them within; sticking out by more than 1.5 cm: ${worst.slice(0, 5).join('  ')}\n`);
    expect(n).toBeGreaterThan(900); expect(off - deep).toBe(0); expect(out4 / n).toBeLessThan(0.01);
    expect(deep / n).toBeLessThan(k === 'pickup' ? 0.14 : 0.1);           // within: the bed of the pickup, wheels behind the skirt, the grille, the gaps under a roof load
  });
  it('is full where people sit, reaches down to the road and leaves room under a mirror', () => {
    for (const k of kinds) {
      const s = shapes[k]; for (let z = s.min[2] + 0.12; z < s.max[2] - 0.12; z += 0.1) for (const y of [0.02, 0.2, 0.5]) expect(probe(s, 0, y, z, out)).toBeLessThan(0); expect(probe(s, 0.4, 1.1, 0.1, out)).toBeLessThan(-0.05);
    }
    expect(shapes.van.max[1]).toBeGreaterThan(1.9); expect(probe(shapes.wagon, 1.08, 0.3, 0.6, out)).toBeGreaterThan(0.08); expect(out[0]).toBeGreaterThan(0.9);
    expect(probe(shapes.pickup, 0, 0.8, -1.5, out)).toBeLessThan(0);
  });
  it('knows the way out: a step along it leads to the outside', () => {
    const r = rng(8);
    for (const k of kinds) {
      let bad = 0;
      for (let i = 0; i < 2000; i++) {
        const s = shapes[k], p: V3 = [(r() * 2 - 1) * 1.3, r() * 2.1, (r() * 2 - 1) * 3], d = probe(s, ...p, out), l = Math.hypot(...out); expect(l).toBeCloseTo(1, 5); if (Math.abs(d) > 0.3) continue;
        const e = probe(s, p[0] - out[0] * d, p[1] - out[1] * d, p[2] - out[2] * d, out); if (Math.abs(e) > 0.05) bad++;
      }
      expect(bad).toBeLessThan(30);
    }
  });
  it('gives distances beyond the grid that are never too large', () => {
    for (const k of kinds) {
      const s = shapes[k];
      for (const p of [[3, 0.5, 0], [0, 4, 0], [0, 0.5, 6], [-4, 3, -7]] as V3[]) {
        const d = probe(s, ...p, out), far = Math.hypot(...p.map((x, a) => Math.max(0, x - s.max[a], s.min[a] - x))); expect(d).toBeGreaterThan(far * 0.7); expect(d).toBeLessThan(far + 0.13);
        expect(Math.hypot(...out)).toBeLessThan(1.001); expect(out[0] * p[0] + out[1] * p[1] + out[2] * p[2]).toBeGreaterThan(0);
      }
    }
  });
  it('stands in the world as the stage draws it', () => {
    const c = { kind: 'wagon' as const, x: 40, y: 7, z: -90, yaw: 2.1, pitch: 0.09, roll: -0.05 }, m = frameOf(c, new Float64Array(12)),
      q = quat.mul(quat.mul(quat.axis([0, 1, 0], c.yaw), quat.axis([1, 0, 0], -c.pitch)), quat.axis([0, 0, 1], c.roll)), r = rng(2);
    for (let i = 0; i < 40; i++) {
      const p: V3 = [r() * 2 - 1, r() * 2, r() * 6 - 3], w = quat.rot(q, p), a = probe(shapes.wagon, ...p, out), n = quat.rot(q, [out[0], out[1], out[2]]), b = distanceTo(shapes.wagon, m, 0, w[0] + c.x, w[1] + c.y, w[2] + c.z, out);
      expect(b).toBeCloseTo(a, 5); for (let k = 0; k < 3; k++) expect(out[k]).toBeCloseTo(n[k], 4);
    }
  });
});

describe.skipIf(!existsSync(join(assets, 'world/nature.png')))('baked shapes of rocks and trees', () => {
  let nature: ReadonlyMap<string, Shape>; const mesh = new Map<string, Float32Array>(), rocky = (k: string) => /^(rock|outcrop)/.test(k);
  beforeAll(async () => {
    nature = readNature(await decodePng(bytes('world/nature.png')))!; const files = { bytes: async (p: string) => bytes(p) } as unknown as Files, open = new Map<string, Gltf>();
    for (const k of NATURE) { const f = [`${k}.glb`, k === 'rock_mossy' ? 'nature.glb' : rocky(k) ? 'rocks.glb' : 'trees2.glb'].find(f => existsSync(join(assets, 'models', f)))!; if (!open.has(f)) open.set(f, await parseGltf(files, `models/${f}`)); mesh.set(k, triangles(open.get(f)!, k)); }
  });
  it.each([...NATURE])('%s: a body lies on what is drawn', k => {
    const T = mesh.get(k)!, s = nature.get(k)!, r = rng(9), cell = s.step, wide = rocky(k) ? 0.55 : 0.8, high = Math.min(rocky(k) ? s.max[1] : 1.6, 1.9); let n = 0, out4 = 0, in4 = 0, sum = 0; expect(T.length).toBeGreaterThan(900);
    for (let i = 0; i < 900; i++) {
      // from every side and from above, at what lies at the height of somebody who tumbles
      const a = r() * Math.PI * 2, m = i % 3, to: V3 = [(r() * 2 - 1) * wide * s.max[0], 0.05 + r() * high, (r() * 2 - 1) * wide * s.max[2]], d: V3 = m === 2 ? [0, -1, 0] : [Math.sin(a) * 0.96, -0.28, Math.cos(a) * 0.96], p = to.map((x, c) => x - d[c] * 5) as V3, t = first(T, p, d); if (!(t < 9)) continue;
      const q = p.map((x, c) => x + d[c] * t) as V3; if (q[1] < 0.05 || q[1] > high || Math.abs(q[0]) > 1.7 || Math.abs(q[2]) > 1.7) continue; const e = probe(s, ...q, out); n++; sum += Math.abs(e); if (e > cell * 0.6) out4++; if (e < -cell * 0.6) in4++;
    }
    if (process.env.TELL) process.stderr.write(`  ${k}: ${n} places, ${(sum / n * 100).toFixed(1)} cm off on average, ${(out4 / n * 100).toFixed(1)} % sink in more than ${(cell * 60).toFixed(0)} cm, ${(in4 / n * 100).toFixed(1)} % hover more than that\n`);
    expect(n).toBeGreaterThan(80); expect(sum / n).toBeLessThan(cell * 0.12); expect(out4 / n).toBeLessThan(0.02); expect(in4 / n).toBeLessThan(0.02);
  });
  it('is closed: whoever is within finds a way out, and nobody slips under a stone', () => {
    for (const k of NATURE) { const s = nature.get(k)!; if (rocky(k)) for (const y of [-0.2, 0, 0.12]) expect(probe(s, 0, y, 0, out), `${k} at ${y}`).toBeLessThan(0); else expect(probe(s, 0, 0.4, 0, out), k).toBeLessThan(-0.05); }
  });
  it('a picture that holds something else is refused', () => { expect(readNature({ w: 85, h: 2, data: new Uint8Array(170) })).toBeNull(); });
});

describe('shapes without the file', () => {
  it('are boxes of the same size', () => {
    const s = boxShapes();
    for (const k of kinds) {
      expect(probe(s[k], 0, 0.5, 0, out)).toBeLessThan(-0.3); expect(probe(s[k], 1.3, 0.5, 0, out)).toBeCloseTo(1.3 - (k === 'wagon' ? 0.93 : k === 'van' ? 0.92 : 0.87), 1); expect(s[k].max[2]).toBeGreaterThan(2.2);
      expect(s[k].min[2]).toBeLessThan(-2.1);
    }
  });
  it('a picture that holds something else is refused', () => { expect(readShapes({ w: 85, h: 2, data: new Uint8Array(170) })).toBeNull(); });
});
