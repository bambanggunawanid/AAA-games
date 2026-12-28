/** The light way draws land and road with few corners, and nobody may see it. Here the surfaces are worked out once more, as the vertex shaders and the triangles make them, on the real land. */
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { beforeAll, describe, expect, it } from 'vitest';
import type { Files } from '../../src/engine/files.ts';
import { FAR, type Land, NEAR, loadLand } from '../../src/engine/land.ts';
import { rng } from '../../src/engine/math.ts';
import { GROW, LEAF, type Patches, QUADS, SKIRT, corners, createPatches } from '../../src/engine/patches.ts';
import { fewWires } from '../../src/engine/extras.ts';
import { awayFromSea } from '../../src/engine/ocean.ts';
import { type Piece, levelOf, slimRoad } from '../../src/engine/road.ts';
import { real } from '../game/world.ts';
import { onRoad, shot } from './shots.ts';

const assets = join(import.meta.dirname, '../../public/assets'), files = { bytes: async (p: string) => { const b = readFileSync(join(assets, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); }, json: async (p: string) => JSON.parse(readFileSync(join(assets, p), 'utf8')) } as unknown as Files;
/** Pixels of a radian on a phone with 720 lines, and what the engine hands over: that by the pixels a square may miss. */
const SHARP = 700, REACH = SHARP / 0.9, step = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

describe.skipIf(!onRoad)('the land of the light way', () => {
  let land: Land, squares: Patches; beforeAll(async () => { land = await loadLand(files, real!); squares = createPatches(land); }, 30000);
  /** `ground` of the vertex shader in terrain.ts: a cubic B-spline through the heights, straight between those of the outer land, lowered below the road. */
  const ground = (x: number, z: number): number => {
    const read = (a: Float32Array, n: number, size: number, by = 1) => { const u = Math.min(n - 1.001, Math.max(0, (x / size + 0.5) * n - 0.5)), v = Math.min(n - 1.001, Math.max(0, (z / size + 0.5) * n - 0.5)), i = Math.floor(u), j = Math.floor(v), p = u - i, q = v - j, k = (j * n + i) * by, w = n * by; return (a[k] * (1 - p) + a[k + by] * p) * (1 - q) + (a[k + w] * (1 - p) + a[k + w + by] * p) * q; };
    if (Math.max(Math.abs(x), Math.abs(z)) >= NEAR / 2 - 1.5) return read(land.far, 1024, FAR); const u = [x, z].map(v => Math.min(2044, Math.max(2, (v / NEAR + 0.5) * 2048 - 0.5))), i = u.map(Math.floor), w = u.map((v, k) => { const t = v - i[k], g = 1 - t; return [g ** 3 / 6, (4 - 6 * t * t + 3 * t ** 3) / 6, (4 - 6 * g * g + 3 * g ** 3) / 6, t ** 3 / 6]; });
    let h = 0; for (let b = 0; b < 4; b++) for (let a = 0; a < 4; a++) h += land.near[(i[1] + b - 1) * 2048 + i[0] + a - 1] * w[0][a] * w[1][b]; return h - 0.45 * (1 - step(4.6, 6.3, read(land.road, 2048, NEAR, 2)));
  };
  const memo = new Map<number, number>(), corner = (x: number, z: number) => { const k = (x + FAR) * 80000 + z + FAR; let h = memo.get(k); if (h === undefined) memo.set(k, h = ground(x, z)); return h; };
  /** Height of a mesh with quads of `s` metres, all cut from the first corner to the last. */
  const mesh = (x: number, z: number, s: number): number => { const i = Math.floor(x / s), j = Math.floor(z / s), p = x / s - i, q = z / s - j, a = corner(i * s, j * s), b = corner(i * s + s, j * s), c = corner(i * s, j * s + s), d = corner(i * s + s, j * s + s); return q > p ? a + (c - a) * q + (d - c) * p : a + (b - a) * p + (d - b) * q; };
  interface Square { x: number; z: number; size: number; m: number }
  const list = (p = squares): Square[] => Array.from({ length: p.count }, (_, i) => ({ x: p.list[i * 4], z: p.list[i * 4 + 1], size: p.list[i * 4 + 2], m: p.list[i * 4 + 3] })), shape = (o: Square, x: number, z: number) => { const s = o.size / QUADS; return mesh(x, z, s) * (1 - o.m) + (o.m ? mesh(x, z, s * 2) * o.m : 0); };
  /** The square over a place, by where its corner lies. */
  const over = (all: Square[]) => { const by = new Map(all.map(o => [`${o.size} ${o.x} ${o.z}`, o])), sizes = [...new Set(all.map(o => o.size))]; return (x: number, z: number): Square[] => sizes.flatMap(s => by.get(`${s} ${Math.floor((x + FAR / 2) / s) * s - FAR / 2} ${Math.floor((z + FAR / 2) / s) * s - FAR / 2}`) ?? []); };
  const pick = (a: number[], p: number) => a.sort((x, y) => x - y)[Math.min(a.length - 1, Math.floor(a.length * p))];

  it('puts its corners where the vertex shader puts them', () => {
    const { row } = corners(land), into = new Float32Array(2049), slack = new Float32Array(2049); let worst = 0, low = 0; for (let j = 0; j <= 2048; j += 97) { row(j, into, slack, 0); for (let i = 0; i <= 2048; i += 3) { worst = Math.max(worst, Math.abs(into[i] - ground(i * 2 - 2048, j * 2 - 2048))); if (slack[i] > 0.4) low++; } } expect(worst).toBeLessThan(2e-3); expect(low).toBeGreaterThan(50);
  });
  it('covers all that is seen once, without a hole and without two in one place, and leaves out what lies wholly under the road', () => {
    const rnd = rng(3); let under = 0, n = 0, high = 0; for (let s = 60; s < 4400; s += 210) {
      const o = shot(s, rnd() * 6.28), inside = (x: number, y: number, z: number) => { for (let p = 0; p < 24; p += 4) if (o.planes[p] * x + o.planes[p + 1] * y + o.planes[p + 2] * z + o.planes[p + 3] < 0) return false; return true; }; squares.select(o.eye, o.planes, REACH); const at = over(list());
      for (let k = 0; k < 6000; k++) { const a = rnd() * 6.283, d = 2 * 7000 ** rnd(), x = o.eye[0] + Math.cos(a) * d, z = o.eye[2] + Math.sin(a) * d; if (Math.max(Math.abs(x), Math.abs(z)) > 16300) continue; const y = land.height(x, z); high = Math.max(high, y); if (y < -13 || !inside(x, y, z)) continue; const m = at(x, z).length; n++; if (m) { expect(m).toBe(1); continue; } under++; expect(land.edge(x, z), `a hole at ${x.toFixed(1)}, ${z.toFixed(1)}`).toBeLessThan(6.05); }
    } expect(n).toBeGreaterThan(5000); expect(under).toBeGreaterThan(50); expect(high).toBeGreaterThan(1100);
  });
  it('lies within a pixel or so of the finest surface, with a fifth of the triangles', () => {
    const off: number[] = []; let triangles = 0, before = 0; const each = QUADS * QUADS * 2 + QUADS * 4; for (let s = 90; s < 4300; s += 260) {
      const o = shot(s); squares.select(o.eye, o.planes, REACH); const all = list(), at = over(all); triangles += all.length * each; for (let k = 0; k < 24; k++) for (let d = 4; d < 3000; d *= 1.12) { const a = k / 24 * 6.283, x = o.eye[0] + Math.cos(a) * d, z = o.eye[2] + Math.sin(a) * d, q = at(x, z)[0]; if (!q || land.edge(x, z) < 6.6 || land.height(x, z) < 0) continue; off.push(Math.abs(shape(q, x, z) - (d < 700 ? mesh(x, z, 1) : ground(x, z))) * SHARP / d); }
      // the squares of 32 x 32 quads that the light way had before, cut by distance alone
      const visit = (size: number, x: number, z: number): void => { const y = land.height(Math.min(16000, Math.max(-16000, x + size / 2)), Math.min(16000, Math.max(-16000, z + size / 2))), lo = y - size * 0.4 - 5, hi = y + size * 0.4 + 5; for (let p = 0; p < 24; p += 4) { const [a, b, c, w] = o.planes.subarray(p, p + 4); if (a * (a > 0 ? x + size : x) + b * (b > 0 ? hi : lo) + c * (c > 0 ? z + size : z) + w < 0) return; } if (hi < -14) return; const dx = Math.max(x - o.eye[0], 0, o.eye[0] - x - size), dz = Math.max(z - o.eye[2], 0, o.eye[2] - z - size); if (size > 32 && Math.hypot(dx, dz) < size * 1.35) { for (let q = 0; q < 4; q++) visit(size / 2, x + (q & 1) * size / 2, z + (q >> 1) * size / 2); return; } before += 2048; }; visit(FAR, -FAR / 2, -FAR / 2);
    } expect(off.length).toBeGreaterThan(3000); expect(pick(off, 0.5)).toBeLessThan(0.3); expect(pick(off, 0.95)).toBeLessThan(1.7); expect(triangles / before).toBeLessThan(0.45);
  }, 30000);
  it('changes its shape without a jump while one rides', () => {
    const jump: number[] = []; let was: ((x: number, z: number) => Square[]) | null = null; const at = real!, places: [number, number][] = []; for (let k = 0; k < 40; k++) for (const d of [-60, -25, -12, 12, 25, 60, 140]) { const p = at.at(700 + 20 * 1.13 ** k); places.push([p.x + p.rx * d, p.z + p.rz * d]); }
    for (let s = 700; s < 760; s += 0.33) { const o = shot(s); squares.select(o.eye, o.planes, REACH); const now = over(list()); if (was) for (const [x, z] of places) { const a = was(x, z)[0], b = now(x, z)[0], d = Math.hypot(x - o.eye[0], z - o.eye[2]); if (a && b && d > 6) jump.push(Math.abs(shape(a, x, z) - shape(b, x, z)) * SHARP / d); } was = now; }
    expect(jump.length).toBeGreaterThan(5000); expect(pick(jump, 1)).toBeLessThan(0.8); expect(GROW).toBeLessThan(0.9);
  }, 30000);
  it('hangs a skirt over every crack between two squares', () => {
    let borders = 0, open = 0, widest = 0; for (const s of [130, 960, 1390, 2100, 3110, 3900]) {
      const o = shot(s); squares.select(o.eye, o.planes, REACH); const all = list(), at = over(all); for (const q of all) for (const [dx, dz] of [[1, 0], [0, 1]]) for (let k = 1; k < 8; k++) {
        const x = q.x + (dx ? q.size : q.size * k / 8 + 0.37), z = q.z + (dz ? q.size : q.size * k / 8 + 0.37), other = at(x + dx * 0.01, z + dz * 0.01)[0]; if (!other || other === q) continue; const a = shape(q, x - dx * 1e-4, z - dz * 1e-4), b = shape(other, x + dx * 1e-4, z + dz * 1e-4), d = Math.hypot(x - o.eye[0], a - o.eye[1], z - o.eye[2]), gap = Math.abs(a - b); borders++; widest = Math.max(widest, gap); if (gap > SKIRT[0] + SKIRT[1] * d) open++;
      }
    } expect(borders).toBeGreaterThan(5000); expect(widest).toBeGreaterThan(0.05); expect(open).toBe(0);
  });
  it('knows whether there is any sea in the picture, and how far away it begins at least', () => {
    const rnd = rng(8), away = awayFromSea(land); let wet = 0, dry = 0, close = 0, n = 0; for (let s = 50; s < 4400; s += 90) for (const turn of [0, 1.6, 3.1, 4.7]) {
      const o = shot(s, turn + rnd() * 0.5), first = away(o.eye[0], o.eye[2]); let near = 1e9; squares.select(o.eye, o.planes, REACH); let any = false; for (let k = 0; k < 180; k++) { const a = k / 180 * 6.283; for (let d = 8; d < 2500; d *= 1.05) { const x = o.eye[0] + Math.cos(a) * d, z = o.eye[2] + Math.sin(a) * d; if (Math.max(Math.abs(x), Math.abs(z)) > 2040) break; if (land.raw(x, z) >= 0) continue; near = Math.min(near, d); let on = true; for (let p = 0; p < 24; p += 4) if (o.planes[p] * x + o.planes[p + 2] * z + o.planes[p + 3] < 0) on = false; if (on) { any = true; break; } } }
      if (any) { wet++; expect(squares.water(), `sea at ${s}`).toBe(true); } else if (!squares.water()) dry++; if (near < 1e8) { expect(first).toBeLessThanOrEqual(near + 1); n++; if (first > near * 0.35) close++; }
    } expect(wet).toBeGreaterThan(50); expect(dry).toBeGreaterThan(5); expect(close / n).toBeGreaterThan(0.5);
  }, 30000);
  it('asks before it goes into a square whether anything of it can be seen', () => {
    const o = shot(900); squares.select(o.eye, o.planes, REACH); const all = squares.count; let asked = 0; squares.seen = (x, z, size) => { asked++; return x + size > o.eye[0]; }; squares.select(o.eye, o.planes, REACH); const half = list(); squares.seen = null; expect(half.length).toBeLessThan(all); expect(half.length).toBeGreaterThan(0); expect(asked).toBeLessThan(all * 2.5); for (const q of half) expect(q.x + q.size).toBeGreaterThan(o.eye[0]); expect(half.every(q => q.size >= LEAF)).toBe(true);
  });
});

describe.skipIf(!onRoad)('the road of the light way', () => {
  const ACROSS = 27, OUT = [0, 0.12, 0.45, 1.1, 2.2, 3.2, 4.2, 5.2, 6.05, 6.7], WIDE = 18; let pos: Float32Array, meta: Float32Array, n = 0, road: { idx: number[]; chunks: Piece[] };
  /** A made-up bed for the road: what it lies on does not matter for the rules, only that it is not flat beside it. */
  beforeAll(() => {
    const c = real!.data.cols; n = real!.data.count; pos = new Float32Array(n * ACROSS * 3); meta = new Float32Array(n * ACROSS * 4); for (let i = 0; i < n; i++) {
      const a = Math.max(0, i - 1), b = Math.min(n - 1, i + 1), dx = c.x[b] - c.x[a], dz = c.z[b] - c.z[a], l = Math.hypot(dx, dz), tx = dx / l, tz = dz / l; for (let k = 0; k < ACROSS; k++) {
        const o = Math.abs(k - 13) - 4, side = Math.sign(k - 13) || 1, hw = side < 0 ? c.hwl[i] : c.hwr[i], e = o >= 0 ? OUT[o] : -hw * -o / 4, d = side * (hw + e), y = c.y[i] - d * Math.tan(c.bank[i]) - (e > 0 ? Math.min(e, 2.2) * 0.05 : 0) + (e > 2.2 ? 0.3 * Math.sin(i * 0.31 + d) * (e - 2.2) / 4 : 0); pos.set([c.x[i] - tz * d, y, c.z[i] + tx * d], (i * ACROSS + k) * 3); meta.set([d, i, e, hw], (i * ACROSS + k) * 4);
      }
    } road = slimRoad(n, pos, meta);
  });
  /** Which column of the full mesh a corner of the light one has its place from. */
  const from = [0, 1, 2, 3, 4, 5, 9, 9, 13, 13, 17, 17, 21, 22, 23, 24, 25, 26], place = (v: number) => { const q = (Math.floor(v / WIDE) * ACROSS + from[v % WIDE]) * 3; return [pos[q], pos[q + 1], pos[q + 2], meta[q / 3 * 4], meta[q / 3 * 4 + 1]]; };
  const triangles = (p: Piece, l: number) => { const out: number[][][] = []; for (let i = p.first[l]; i < p.first[l] + p.count[l]; i += 3) out.push([0, 1, 2].map(k => place(road.idx[i + k]))); return out; };
  /** How far a corner of the full mesh lies beside the triangle that has its distance and offset along the road. */
  const beside = (all: number[][][], q: number): number => { const d = meta[q * 4], s = meta[q * 4 + 1]; let best = 1e9; for (const [a, b, c] of all) { const ux = b[3] - a[3], uy = b[4] - a[4], vx = c[3] - a[3], vy = c[4] - a[4], w = ux * vy - uy * vx; if (Math.abs(w) < 1e-9) continue; const px = d - a[3], py = s - a[4], f = (px * vy - py * vx) / w, g = (ux * py - uy * px) / w; if (f < -1e-3 || g < -1e-3 || f + g > 1.001) continue; best = Math.min(best, Math.hypot(...[0, 1, 2].map(k => a[k] + (b[k] - a[k]) * f + (c[k] - a[k]) * g - pos[q * 3 + k]))); } return best; };

  it('has exactly the surface of the full mesh close by, with half of its triangles', () => {
    for (const m of [3, 40, 77, 120]) { const all = triangles(road.chunks[m], 0); expect(all.length).toBe(32 * 28); let worst = 0; for (let i = m * 32; i <= m * 32 + 32; i += 3) for (let k = 0; k < ACROSS; k++) worst = Math.max(worst, beside(all, i * ACROSS + k)); expect(worst).toBeLessThan(2e-3); }
  });
  it('knows how far a coarser level lies beside it, and takes it only where nobody sees that', () => {
    for (const m of [9, 40, 63, 99]) { const p = road.chunks[m]; for (let l = 1; l < p.miss.length; l++) { const all = triangles(p, l); let worst = 0; for (let i = m * 32; i <= m * 32 + 32; i++) for (let k = 5; k <= 21; k += 4) worst = Math.max(worst, beside(all, i * ACROSS + k)); expect(worst, `piece ${m} level ${l}`).toBeLessThan(p.miss[l] + 0.01); expect(p.miss[l]).toBeGreaterThanOrEqual(p.miss[l - 1]); } }
    let sum = 0, most = 0; for (let s = 60; s < 4400; s += 124) { const o = shot(s); let one = 0; for (const p of road.chunks) { let on = true; for (let q = 0; q < 24; q += 4) if (o.planes[q] * p.c[0] + o.planes[q + 1] * p.c[1] + o.planes[q + 2] * p.c[2] + o.planes[q + 3] < -p.r) on = false; if (!on) continue; const l = levelOf(p, o.eye, SHARP), d = Math.hypot(...[0, 1, 2].map(a => Math.max(p.box[a] - o.eye[a], 0, o.eye[a] - p.box[a + 3]))); expect(p.miss[l] * SHARP).toBeLessThanOrEqual(d * 0.75 + 1e-6); one += p.count[l] / 3; } sum += one; most = Math.max(most, one); } expect(sum / 36).toBeLessThan(9000); expect(most).toBeLessThan(18000);
  });
  it('fits together whatever levels two neighbours have: both use every corner of the row between them', () => {
    const edges = (p: Piece, l: number, row: number) => { const out = new Set<string>(); for (let i = p.first[l]; i < p.first[l] + p.count[l]; i += 3) for (let k = 0; k < 3; k++) { const a = road.idx[i + k], b = road.idx[i + (k + 1) % 3]; if (Math.floor(a / WIDE) === row && Math.floor(b / WIDE) === row) out.add([a % WIDE, b % WIDE].sort((x, y) => x - y).join()); } return [...out].sort(); };
    const full = edges(road.chunks[10], 0, 320); expect(full.length).toBe(14); for (const m of [0, 10, 64, road.chunks.length - 1]) { const p = road.chunks[m], last = Math.min(n - 1, m * 32 + 32); for (let l = 0; l < p.miss.length; l++) { expect(edges(p, l, m * 32), `first row, level ${l}`).toEqual(full); expect(edges(p, l, last), `last row, level ${l}`).toEqual(full); } }
  });
});

describe('the wires of the light way', () => {
  const N = 16, SPANS = 60, sag = 1.35, hang = (i: number, w: number, t: number) => [w - 1, 20 - sag * 4 * t * (1 - t), -(i + t) * 46], seg: number[] = []; for (let i = 0; i < SPANS; i++) for (let w = 0; w < 3; w++) for (let k = 0; k < N; k++) seg.push(...hang(i, w, k / N), 0, ...hang(i, w, (k + 1) / N), 0);
  const few = fewWires(seg, N), all = Float32Array.from({ length: 24 }, (_, i) => (i % 4 === 3 ? 1e6 : 0)), pieces = (runs: number[]) => runs.flatMap((_, i) => (i % 2 ? [] : Array.from({ length: runs[i + 1] }, (_, k) => few.data.slice((runs[i] + k) * 8, (runs[i] + k) * 8 + 8))));
  it('have as many pieces as one can see, never a gap, and end where a wire is too thin to be seen', () => {
    const eye = [3, 2, -300], list = pieces([...few.choose(eye, all)]); expect(list.length).toBeLessThan(SPANS * 3 * 3.4); const far = new Map<string, number>(); for (const [x, , z, , , , z1] of list) { const span = Math.floor(-(z + z1) / 2 / 46), key = `${span} ${x}`; far.set(key, (far.get(key) ?? 0) + z - z1); }
    for (let i = 0; i < SPANS; i++) { const d = Math.abs(-(i + 0.5) * 46 - eye[2]); for (const w of [-1, 0, 1]) { const length = far.get(`${i} ${w}`); if (d < 600) expect(length, `span ${i}`).toBeCloseTo(46, 3); else if (d > 720) expect(length).toBeUndefined(); } }
    for (const [x, y, z, , x1, y1, z1] of list) { const t = (-(z + z1) / 2 / 46) % 1, d = Math.hypot(x - eye[0], y - eye[1], (z + z1) / 2 - eye[2]); expect(Math.abs((y + y1) / 2 - hang(0, 0, t)[1]) * SHARP / d).toBeLessThan(1.6); expect(x).toBe(x1); }
  });
  it('are drawn in a few pieces of the list, and only those in the picture', () => {
    const runs = few.choose([3, 2, -300], all).length / 2; expect(runs).toBeLessThan(10); const ahead = Float32Array.from([0, 0, -1, -300, ...all.slice(4)]), half = pieces([...few.choose([3, 2, -300], ahead)]); expect(half.length).toBeGreaterThan(20); for (const p of half) expect(p[2]).toBeLessThan(-300 + 60); expect(few.choose([0, 0, 9000], all).length).toBe(0);
  });
});
