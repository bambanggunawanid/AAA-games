/** Grass planted in JavaScript is the grass that the compute shader PLANT in grass.ts plants: here that shader once more, place by place, on the real land. */
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { beforeAll, describe, expect, it } from 'vitest';
import { type Files, decodePng } from '../../src/engine/files.ts';
import { type Fields, type Look, type Meadow, KINDS, PARTS, PLANT, createMeadow } from '../../src/engine/gl/meadow.ts';
import { loadLand } from '../../src/engine/land.ts';
import { rng } from '../../src/engine/math.ts';
import { noisePixels } from '../../src/engine/surface.ts';
import { real } from '../game/world.ts';
import { shot } from './shots.ts';

const world = join(import.meta.dirname, '../../public/assets'), bytes = async (p: string) => { const b = readFileSync(join(world, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer; }, files = { bytes, json: async (p: string) => JSON.parse(readFileSync(join(world, p), 'utf8')) } as unknown as Files;
interface Tuft { x: number; y: number; z: number; size: number; keep: number; kind: number; level: number; cast: boolean; seen: boolean; close: boolean }

/** The shader, with numbers as exact as the graphics card has them. */
function shader(f: Fields, o: Look): Tuft[] {
  const F = Math.fround, fract = (v: number) => F(v - Math.floor(v)), mix = (a: number, b: number, t: number) => a * (1 - t) + b * t, step = (a: number, b: number, v: number) => { const t = Math.min(1, Math.max(0, (v - a) / (b - a))); return t * t * (3 - 2 * t); };
  const dot3 = (q: number[]) => { const k = F(33.33), t = [F(q[1] + k), F(q[2] + k), F(q[0] + k)]; return F(F(F(q[0] * t[0]) + F(q[1] * t[1])) + F(q[2] * t[2])); };
  const hash22 = (x: number, y: number) => { let q = [fract(F(x * F(0.1031))), fract(F(y * F(0.1030))), fract(F(x * F(0.0973)))]; const d = dot3(q); q = q.map(v => F(v + d)); return [fract(F(F(q[0] + q[1]) * q[2])), fract(F(F(q[0] + q[2]) * q[1]))]; };
  const hash21 = (x: number, y: number) => { let q = [x, y, x].map(v => fract(F(v * F(0.1031)))); const d = dot3(q); q = q.map(v => F(v + d)); return fract(F(F(q[0] + q[1]) * q[2])); };
  /** textureSampleLevel of the first level: `n` texels a side, `c` of `by` numbers in each. */
  const sample = (a: ArrayLike<number>, n: number, by: number, c: number, u: number, v: number, repeat = false) => { const x = u * n - 0.5, y = v * n - 0.5, i = Math.floor(x), j = Math.floor(y), p = x - i, q = y - j, w = (k: number) => (repeat ? ((k % n) + n) % n : Math.min(n - 1, Math.max(0, k))), at = (e: number, g: number) => a[(w(j + g) * n + w(i + e)) * by + c]; return mix(mix(at(0, 0), at(1, 0), p), mix(at(0, 1), at(1, 1), p), q); };
  const noise = noisePixels(), vnoise = (x: number, z: number) => sample(noise, 512, 2, 0, x / 64, z / 64, true) / 255, fbm2 = (x: number, z: number) => sample(noise, 512, 2, 1, x / 64, z / 64, true) / 255, H = f.near, h = (i: number, j: number) => H[Math.min(2047, Math.max(0, j)) * 2048 + Math.min(2047, Math.max(0, i))];
  const normal = (i: number, j: number) => { const x = (h(i - 1, j) - h(i + 1, j)) * 2 + h(i - 1, j - 1) - h(i + 1, j - 1) + h(i - 1, j + 1) - h(i + 1, j + 1), z = (h(i, j - 1) - h(i, j + 1)) * 2 + h(i - 1, j - 1) - h(i - 1, j + 1) + h(i + 1, j - 1) - h(i + 1, j + 1), l = Math.hypot(x, 16, z); return [x / l, z / l]; };
  const smooth = (x: number, z: number) => { const u = [x, z].map(v => Math.min(2044, Math.max(2, (v / 4096 + 0.5) * 2048 - 0.5))), i = u.map(Math.floor), w = u.map((v, k) => { const t = v - i[k], g = 1 - t; return [g ** 3 / 6, (4 - 6 * t * t + 3 * t ** 3) / 6, (4 - 6 * g * g + 3 * g ** 3) / 6, t ** 3 / 6]; }); let s = 0; for (let b = 0; b < 4; b++) for (let a = 0; a < 4; a++) s += h(i[0] + a - 1, i[1] + b - 1) * w[0][a] * w[1][b]; return s; };
  const out: Tuft[] = [], cam = o.eye, s = o.spacing, half = 48; for (let ring = 0; ring < 4; ring++) for (let b = 0; b < 96; b++) for (let a = 0; a < 96; a++) {
    const st = 1 << ring, cx = (Math.round(cam[0] / (s * st)) + a - half) * st, cz = (Math.round(cam[2] / (s * st)) + b - half) * st, stays = cx % (2 * st) === 0 && cz % (2 * st) === 0, r = hash22(cx + 0.5, cz + 0.5), r2 = hash22(F(F(cx * F(1.7)) + F(91.3)), F(F(cz * F(1.7)) + F(91.3)));
    const x = (cx + (r[0] - 0.5) * 1.1 * Math.min(st, 2)) * s, z = (cz + (r[1] - 0.5) * 1.1 * Math.min(st, 2)) * s, d2 = Math.hypot(x - cam[0], z - cam[2]), reach = s * st * (half - 2), inner = ring ? reach * 0.5 : 0; if (d2 >= reach || d2 < inner || d2 > o.far || Math.max(Math.abs(x), Math.abs(z)) >= 2046.5) continue;
    let keep = 1; if (!stays) keep = 1 - step(reach * 0.70, reach * 0.98, d2); keep *= 1 - step(o.far * 0.72, o.far, d2); if (keep <= 0.02) continue; const u = x / 4096 + 0.5, v = z / 4096 + 0.5, e = [0, 1].map(c => sample(f.road, 2048, 2, c, u, v)); if (e[0] < 0.12) continue;
    const g = [0, 1, 2, 3].map(c => sample(f.control, 1024, 4, c, u, v) / 255), l = [0, 1, 2, 3].map(c => sample(f.light, 1024, 4, c, u, v) / 255), big = fbm2(x / 90, z / 90), verge = step(0.1, 2.6, e[0]); let density = g[0] * (0.55 + 0.75 * step(0.25, 0.6, fbm2(x / 3.7 + 11, z / 3.7 + 11))) * (1 - 0.85 * g[3]) * (1 - 0.6 * g[1]) * (1 - l[2]); density *= mix(0.34, 1, verge); if (r2[0] > density * 1.25) continue;
    let y = smooth(x, z); if (e[0] < 6) y += e[1] * (1 - step(2.2, 6, e[0])); if (y < 1.6) continue; const i = Math.floor(u * 2048 - 0.5), j = Math.floor(v * 2048 - 0.5), p = u * 2048 - 0.5 - i, q = v * 2048 - 0.5 - j, n = [0, 1].map(c => mix(mix(normal(i, j)[c], normal(i + 1, j)[c], p), mix(normal(i, j + 1)[c], normal(i + 1, j + 1)[c], p), q)), up = Math.sqrt(Math.max(0.05, 1 - n[0] ** 2 - n[1] ** 2)); if (up < 0.62) continue;
    const drift = vnoise(x / 9 + 70, z / 9 + 70) + (r2[1] - 0.5) * 0.55; let kind = 0; if (drift > 0.42) kind = 1; if (drift > 0.68) kind = 2; if (verge < 0.75 + (r[0] - 0.5) * 0.6 || density < 0.32) kind = 3; const bloom = vnoise(x / 21 + 5, z / 21 + 5), which = vnoise(x / 34 + 30, z / 34 + 30), spot = hash21(F(F(cx * F(3.1)) + 7), F(F(cz * F(3.1)) + 7)); if (bloom > 0.66 && spot < (bloom - 0.62) * 2.1) kind = which < 0.42 ? 4 : which > 0.58 ? 6 : 5; else if (spot > 0.985) kind = 7;
    const size = mix(0.72, 1.28, r[1]) * mix(0.78, 1.16, big) * mix(0.62, 1, verge) * (1 + 0.2 * Math.max(ring - 1, 0)) * (0.35 + 0.65 * keep), dist = Math.hypot(x - cam[0], y - 0.035 - cam[1], z - cam[2]), P = o.planes; let seen = true, edge = 1; for (let k = 0; k < 24; k += 4) { const t = P[k] * x + P[k + 1] * (y - 0.035 + 0.4) + P[k + 2] * z + P[k + 3] + size + 1.6; edge = Math.min(edge, Math.abs(t)); if (t < 0) seen = false; }
    const J = dist * mix(0.9, 1.1, r2[0]); out.push({ x, y: y - 0.035, z, size, keep, kind, level: J < o.lod0 ? 0 : J < o.lod1 ? 1 : 2, cast: dist < o.cast && kind !== 3, seen, close: edge < 0.7 || Math.min(Math.abs(J - o.lod0), Math.abs(J - o.lod1), Math.abs(dist - o.cast), Math.abs(d2 - reach), Math.abs(d2 - inner)) < 1e-3 });
  }
  return out;
}

describe.skipIf(!existsSync(join(world, 'world/control.png')) || !real)('grass without compute shaders', () => {
  let f: Fields; const look = (s: number, turn = 0, step = 2): Look => { const c = shot(s, turn), q = [[0.22, 36, 0.28], [0.36, 55, 0.42], [0.55, 80, 0.56], [0.8, 115, 0.78]][step]; return { eye: c.eye, planes: c.planes, boxes: [null, null], spacing: 0.33 / Math.sqrt(Math.max(0.25, q[0])), far: q[1], lod0: 7.5 * q[2], lod1: 24 * q[2], cast: 24 }; }, everywhere = Float32Array.from([1, 0, 0, 0, 0, 1e-9, 0, 0, 0, 0, 1e-9, 0, 0, 0, 0, 1]);
  beforeAll(async () => { const px = async (n: string) => (await decodePng(await bytes(`world/${n}.png`))).data as Uint8Array, land = await loadLand(files, real!); f = { near: land.near, road: land.road, control: await px('control'), light: await px('light'), noise: noisePixels() }; }, 30000);
  /** Place of a tuft to a centimetre. */
  const at = (x: number, z: number) => `${Math.round(x * 100)} ${Math.round(z * 100)}`, tufts = (m: Meadow, k: number, part: number) => [...m.ids.subarray(m.start[k * PARTS + part], m.start[k * PARTS + part] + m.count[k * PARTS + part])].map(id => m.plants.subarray(id * PLANT, id * PLANT + PLANT));

  /** How much of a tuft is left at the edge of its ring, as the vertex shader sees it. */
  const left = (p: Float32Array, o: Look): number => { const d = Math.hypot(p[0] - o.eye[0], p[2] - o.eye[2]), st = (a: number, b: number) => { const t = Math.min(1, Math.max(0, (d - a) / (b - a))); return t * t * (3 - 2 * t); }; return (p[7] > 0 ? 1 - st(p[7] * 0.70, p[7] * 0.98) : 1) * (1 - st(o.far * 0.72, o.far)); };

  it('stands in the same places, as large and at the same levels', () => {
    const rnd = rng(4), m = createMeadow(f); let sum = 0; for (const [s, step] of [[120, 2], [640, 0], [1980, 3], [2130, 1], [3700, 2]]) {
      const o = look(s, rnd() * 6, step); m.update(o, () => true); expect(m.missing).toBe(0); const want = shader(f, o).filter(t => t.seen || t.close), got = new Set<string>(); let odd = 0; const by = new Map(want.map(t => [`${t.kind} ${at(t.x, t.z)}`, t]));
      for (let k = 0; k < KINDS; k++) for (let l = 0; l < 3; l++) for (const p of tufts(m, k, l)) {
        const keep = left(p, o); if (keep <= 0.021) continue;                                           // the vertex shader lets those vanish
        const key = `${k} ${at(p[0], p[2])}`, t = by.get(key); if (!t) { odd++; continue; } expect(got.has(key), 'nothing twice').toBe(false); got.add(key); if (!t.close) expect(t.level).toBe(l); expect(Math.abs(t.keep - keep)).toBeLessThan(2e-3); expect(Math.abs(t.size - p[3] * (0.35 + 0.65 * keep))).toBeLessThan(5e-3); expect(Math.abs(t.y - p[1])).toBeLessThan(5e-3);
      }
      const gone = want.filter(t => t.seen && !t.close && t.keep > 0.022 && !got.has(`${t.kind} ${at(t.x, t.z)}`)); expect(odd / want.length, `more than there should be at ${s}`).toBeLessThan(0.004); expect(gone.length / want.length, `missing at ${s}`).toBeLessThan(0.004); sum += want.length;                  // a place rounded to the next centimetre, or a choice right on its border
    } expect(sum).toBeGreaterThan(3000);
  }, 60000);
  it('throws the same shadows into boxes that hold everything', () => {
    const o = look(640), m = createMeadow(f); o.boxes = [new Float32Array(16), null]; m.update(o, () => true); const want = shader(f, { ...o, planes: everywhere }).filter(t => t.cast && t.keep > 0.032).map(t => at(t.x, t.z)), got = new Set(Array.from({ length: KINDS }, (_, k) => tufts(m, k, 3)).flat().filter(p => left(p, o) > 0.032).map(p => at(p[0], p[2]))); expect(want.length).toBeGreaterThan(200); expect(want.filter(w => !got.has(w)).length / want.length).toBeLessThan(0.01); expect(Math.abs(got.size / want.length - 1)).toBeLessThan(0.03);
  }, 30000);
  it('does not grow through the asphalt, not even where the bridge begins and ends, but beside it', () => {
    const track = real!, everywhere = Float32Array.from({ length: 24 }, (_, i) => (i % 4 === 3 ? 1e6 : 0)), seen = new Set<string>(); let beside = 0; const on: string[] = [];
    for (const from of [600, 2440, 2600, 3300]) for (let s = from; s < from + 160; s += 12) {
      const c = track.at(s), m = createMeadow(f); m.update({ eye: [c.x, c.y + 1.7, c.z], planes: everywhere, boxes: [null, null], spacing: 0.33 / Math.sqrt(0.55), far: 26, lod0: 5, lod1: 14, cast: 0 }, () => true);
      for (let k = 0; k < KINDS; k++) for (let l = 0; l < 3; l++) for (const id of m.ids.subarray(m.start[k * PARTS + l], m.start[k * PARTS + l] + m.count[k * PARTS + l])) {
        const p = m.plants.subarray(id * PLANT, id * PLANT + PLANT), key = `${p[0].toFixed(2)} ${p[2].toFixed(2)}`; if (seen.has(key)) continue; seen.add(key);
        const a = track.project(p[0], p[2], s), r = track.at(a.s), half = a.d < 0 ? r.hwl : r.hwr, deck = track.surfaceY(a.s, a.d), off = Math.abs(a.d) - half;
        if (off < -0.1 && p[1] + p[3] > deck + 0.05 && p[1] < deck + 0.3) on.push(`${a.s.toFixed(0)} m`); else if (off > 0.6 && off < 9) beside++;
      }
    }
    expect(on).toEqual([]); expect(beside).toBeGreaterThan(3000);
  });
  it('plants a tile once and only as long as there is time', () => {
    const m = createMeadow(f), o = look(700); let left = 40; m.update(o, () => left-- > 0); expect(m.fresh.length).toBe(40); expect(m.missing).toBeGreaterThan(0); const first = m.fresh.splice(0); for (let i = 0; i < 40 && (i === 0 || m.missing); i++) { left = 60; m.update(o, () => left-- > 0); } expect(m.missing).toBe(0); m.update(o, () => true); const all = [...first, ...m.fresh]; expect(new Set(all).size).toBe(all.length);
    m.fresh.length = 0; m.update(o, () => true); expect(m.fresh.length).toBe(0); m.update(look(702), () => true); expect(m.fresh.length).toBeLessThan(80); m.fresh.length = 0; m.update({ ...look(702), spacing: 0.7 }, () => true); expect(m.fresh.length).toBeGreaterThan(200);                       // another quality: everything anew
  }, 30000);
});
