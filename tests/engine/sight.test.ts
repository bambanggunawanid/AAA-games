/** The table of what can be seen from where (world/sight.png): it belongs to this world, it is read rightly, and it never denies what a line of sight over the land finds. These lines go over the land as
 *  terrain.ts draws it, written down here once more, to real corners of the models: nothing of it is shared with tools/bake-sight.mjs. */
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { beforeAll, describe, expect, it } from 'vitest';
import { type Files, decodePng } from '../../src/engine/files.ts';
import { type Land, loadLand } from '../../src/engine/land.ts';
import { type V3, quat, rng, v3 } from '../../src/engine/math.ts';
import { STEPS, qualityFor } from '../../src/engine/quality.ts';
import type { InstanceFile } from '../../src/engine/scene.ts';
import { type Baked, LONG, MEADOW, ROOMS, SECTORS, type Sight, createSight, pieces, places, readSight, sumOf } from '../../src/engine/sight.ts';
// @ts-expect-error a tool in plain JavaScript
import { HALF, QUADS, SPLIT, world } from '../../tools/bake-sight.mjs';
// @ts-expect-error a tool in plain JavaScript
import { openGlb } from '../../tools/pack-models.mjs';
import { real } from '../game/world.ts';
import { bench, canServe } from './webgl.ts';

const root = join(import.meta.dirname, '../..'), assets = join(root, 'public/assets'), there = existsSync(join(assets, 'world/sight.png')) && !!real, bytes = async (p: string) => { const b = readFileSync(join(assets, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer; }, files = { bytes, json: async (p: string) => JSON.parse(readFileSync(join(assets, p), 'utf8')) } as unknown as Files;
const track = real!; let table: Baked, land: Land, lists: InstanceFile[], S: Sight;
beforeAll(async () => { if (!there) return; table = readSight(await decodePng(await bytes('world/sight.png')))!; land = await loadLand(files, track); lists = ['instances', 'dress', 'crowd'].map(n => JSON.parse(readFileSync(join(assets, `world/${n}.json`), 'utf8'))); S = createSight(table, track); }, 60000);

/** A place `d` metres beside the road and `h` above it. */
const place = (s: number, d: number, h: number): V3 => { const p = track.at(s), l = Math.hypot(p.tx, p.tz); return [p.x - p.tz / l * d, track.surfaceY(s, Math.max(-p.hwl, Math.min(p.hwr, d))) + h, p.z + p.tx / l * d]; };

/* ---------- the land as it is drawn ---------- */
const mix = (a: number, b: number, t: number) => a + (b - a) * t, step = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); }, pyramids = new Map<Float32Array, Float32Array[]>();
function mips(a: Float32Array, n: number): Float32Array[] { let m = pyramids.get(a); if (m) return m; pyramids.set(a, m = [a]); for (let k = n; m.length < 7; k >>= 1) { const s = m[m.length - 1], q = k >> 1, o = new Float32Array(q * q); for (let j = 0; j < q; j++) for (let i = 0; i < q; i++) { const c = (j * k + i) * 2; o[j * q + i] = (s[c] + s[c + 1] + s[c + k] + s[c + k + 1]) / 4; } m.push(o); } return m; }
const read = (a: Float32Array, n: number, size: number, x: number, z: number) => { const u = Math.min(n - 1.001, Math.max(0, (x / size + 0.5) * n - 0.5)), v = Math.min(n - 1.001, Math.max(0, (z / size + 0.5) * n - 0.5)), i = Math.floor(u), j = Math.floor(v), k = j * n + i; return mix(mix(a[k], a[k + 1], u - i), mix(a[k + n], a[k + n + 1], u - i), v - j); };
/** hSmooth, heightAt and the ducking under the road in terrain.ts. */
function corner(x: number, z: number, level: number): number {
  if (Math.max(Math.abs(x), Math.abs(z)) >= 2046.5) { const m = Math.min(5, Math.max(0, level - 5)); return read(mips(land.far, 1024)[m], 1024 >> m, 32768, x, z); } let h = 0;
  if (level <= 1) { const u = Math.min(2044, Math.max(2, (x / 4096 + 0.5) * 2048 - 0.5)), v = Math.min(2044, Math.max(2, (z / 4096 + 0.5) * 2048 - 0.5)), i = Math.floor(u), j = Math.floor(v), w = (f: number) => [(1 - f) ** 3 / 6, (4 - 6 * f * f + 3 * f ** 3) / 6, (4 - 6 * (1 - f) ** 2 + 3 * (1 - f) ** 3) / 6, f ** 3 / 6], a = w(u - i), b = w(v - j); for (let q = 0; q < 4; q++) for (let p = 0; p < 4; p++) h += land.near[(j + q - 1) * 2048 + i + p - 1] * a[p] * b[q]; }
  else { const m = Math.min(level - 1, 6); h = read(mips(land.near, 2048)[m], 2048 >> m, 4096, x, z); }
  const r = land.edge(x, z); return h - 0.45 * (1 - step(4.6, 6.3, r)) - level * 0.25 * (1 - step(6, 9, r));
}
/** The triangles between the corners, `s` metres apart. */
function mesh(x: number, z: number, level: number, s = 2 ** level): number { const i = Math.floor(x / s), j = Math.floor(z / s), p = x / s - i, q = z / s - j, a = corner(i * s, j * s, level), b = corner((i + 1) * s, j * s, level), c = corner(i * s, (j + 1) * s, level), d = corner((i + 1) * s, (j + 1) * s, level); return (i + j) & 1 ? (p + q < 1 ? a + (b - a) * p + (c - a) * q : d + (c - d) * (1 - p) + (b - d) * (1 - q)) : p > q ? a + (b - a) * p + (d - b) * q : a + (d - c) * p + (c - a) * q; }
/** The lowest that the light way draws there for a lens `d` metres away: patches of 32 * 2^l m begin at `terrain` times their size, and long before that the finer ones ease into them. `coarse`: with half as many corners. */
function ground(x: number, z: number, d: number, coarse: boolean): number {
  const l = Math.max(0, Math.floor(Math.log2(Math.max(1, d) / (32 * 1.35)))), more = coarse ? 2 : 1; let h = Math.min(mesh(x, z, l, 2 ** l * more), d > 32 * 1.35 * 1.44 * 2 ** l ? mesh(x, z, l + 1, 2 ** (l + 1) * more) : 1e9);
  if (Math.max(Math.abs(x), Math.abs(z)) < 2040) { const e = land.edge(x, z); if (e < 5) h = Math.max(h, land.height(x, z) - 0.15); } return h;                                   // the strip of the road lies over it
}
/** Whether nothing of the land stands between them. */
function open(e: V3, p: V3, coarse: boolean): boolean { const dx = p[0] - e[0], dy = p[1] - e[1], dz = p[2] - e[2], l = Math.hypot(dx, dz); for (let d = 0.8; d < l - 0.4; d += Math.max(0.8, d * 0.006)) { const k = d / l, y = e[1] + dy * k; if (y > 700) return true; if (ground(e[0] + dx * k, e[2] + dz * k, Math.hypot(d, y - e[1]), coarse) > y) return false; } return true; }

/* ---------- things with their real corners ---------- */
const shapes = new Map<string, Float32Array>(), where: Record<string, string> = {}; const fileOf = (name: string) => { if (!Object.keys(where).length) for (const f of ['oak_a', 'oak_b', 'oak_c', 'cypress_a', 'cypress_b', 'shrubs', 'rocks', 'seastacks', 'props', 'bridge', 'arch', 'village', 'wagon', 'van', 'pickup', 'crowd', 'street', 'places', 'trees2', 'nature', 'event', 'animals']) { const b = readFileSync(join(assets, `models/${f}.glb`)), j = JSON.parse(b.subarray(20, 20 + b.readUInt32LE(12)).toString('utf8')); for (const n of j.nodes) { const m = /^(.+?)_LOD0$/.exec(n.name ?? ''); if (m) where[m[1]] = f; } } return where[name]; };
/** Corners of the finest level; of many every so-manyth, and always the highest ones and those farthest out. */
function corners(name: string): Float32Array {
  let P = shapes.get(name); if (P) return P; const { j, bin } = openGlb(readFileSync(join(assets, `models/${fileOf(name)}.glb`))), node = j.nodes.find((n: { name: string }) => n.name === `${name}_LOD0`), all: number[] = [];
  for (const p of j.meshes[node.mesh].primitives) { const a = j.accessors[p.attributes.POSITION], v = j.bufferViews[a.bufferView], o = bin.byteOffset + (v.byteOffset ?? 0) + (a.byteOffset ?? 0), d = new DataView(bin.buffer, o), st = v.byteStride || 12; for (let i = 0; i < a.count; i++) for (let k = 0; k < 3; k++) all.push(d.getFloat32(i * st + k * 4, true)); }
  const n = all.length / 3, pick = new Set<number>(); for (let q = 0; q < 26; q++) { const w = q * 2.4, up = 1 - q / 13, dir = [Math.cos(w) * Math.sqrt(1 - up * up), up + 0.15, Math.sin(w) * Math.sqrt(1 - up * up)]; let best = 0, most = -1e9; for (let i = 0; i < n; i++) { const v = all[i * 3] * dir[0] + all[i * 3 + 1] * dir[1] + all[i * 3 + 2] * dir[2]; if (v > most) { most = v; best = i; } } pick.add(best); } for (let i = 0; i < 14; i++) pick.add(Math.floor(n * i / 14));
  shapes.set(name, P = Float32Array.from([...pick].flatMap(i => all.slice(i * 3, i * 3 + 3)))); return P;
}
interface Thing { name: string; p: V3; q: [number, number, number, number]; s: number }
let things: Thing[] = []; const thing = (i: number): Thing => things[i] ??= (() => { let k = i; for (const l of lists) { if (k < l.count) return { name: l.types[l.type[k]], p: [l.pos[k * 3] / 100, l.pos[k * 3 + 1] / 100, l.pos[k * 3 + 2] / 100], q: quat.norm(l.quat.slice(k * 4, k * 4 + 4)), s: l.scale[k] / 1000 } as Thing; k -= l.count; } throw new Error('no such thing'); })();
const seesThing = (e: V3, i: number, coarse: boolean): boolean => { const t = thing(i), P = corners(t.name); for (let k = 0; k < P.length; k += 3) if (open(e, v3.add(t.p, quat.rot(t.q, [P[k] * t.s, P[k + 1] * t.s, P[k + 2] * t.s])), coarse)) return true; return false; };
const bit = (a: Uint32Array, i: number) => (a[i >> 5] >>> (i & 31) & 1) === 1;

it('counts on no finer land than is drawn', () => {
  for (const q of ['least', 'low', 'medium', 'high', 'ultra'] as const) expect(qualityFor(q, '', true).terrain, q).toBeGreaterThanOrEqual(SPLIT); expect(STEPS.every(s => !('terrain' in s))).toBe(true);
  for (const q of ['least', 'low', 'medium', 'high', 'ultra'] as const) expect(qualityFor(q, '', true).grassFar, q).toBeLessThan(MEADOW - 50);
  // corners of a patch of 32 m: the table allows for half as many as in the full way, not for fewer. If terrain.ts says it in another way now, look at SPLIT, QUADS and HALF in tools/bake-sight.mjs and run tools/sight.mjs
  const text = readFileSync(join(root, 'src/engine/terrain.ts'), 'utf8'), leaf = /\bLEAF = (\d+)/.exec(text), quads = /\bQUADS\w* = ([^,;]+)/.exec(text); expect(leaf && quads, 'corners of the land in terrain.ts').toBeTruthy(); expect(Math.min(...quads![1].match(/\d+/g)!.map(Number)) / +leaf![1]).toBeGreaterThanOrEqual(QUADS / 32 / 2 ** HALF);
});

describe.skipIf(!there)('what can be seen from the road', () => {
  it('was made for this very world; if not: node tools/bake-sight.mjs', async () => { expect(table).not.toBeNull(); expect(table.print).toBe((await world(root)).print); expect(table.things).toBe(lists.reduce((n, l) => n + l.count, 0)); expect(table.sum).toBe(sumOf(lists)); expect(table.road).toBe(pieces(track.data.count)); expect(readFileSync(join(assets, 'world/sight.png')).length).toBeLessThan(1.2 * 1048576); }, 120000);

  it('knows on which piece of road and how high above it the lens is, and when it does not know', () => {
    const T = createSight(table, track), at = (e: V3) => { T.look(e); return T.at; }, n = table.road; expect(T.at).toBe(-1); expect(T.things).toBeNull(); expect(T.land(0, 3, 3) && T.road(0, 9) && T.grass(0, 0, 1, 1) && T.sea(1, 0.1)).toBe(true);
    for (const s of [31, 640.5, 1549, 1690, 2600, 3500, 4289, 4400]) { const i = Math.floor(s / LONG); expect(at(place(s, 1.5, 1.4))).toBe(i); expect(at(place(s, 1.5, ROOMS[0].high + 0.3))).toBe(n + i); expect(at(place(s, -9, 1.2))).toBe(n + i); expect(at(place(s, 1, ROOMS[ROOMS.length - 1].high + 0.2))).toBe(-1); expect(at(place(s, 0, 60))).toBe(-1); }
    for (const p of land.info.shots!) expect(at([p.x, p.y, p.z]), `the title film at "${p.name}"`).toBeGreaterThanOrEqual(0); const v = T.version; T.look(place(700, 1, 1)); T.look(place(701, 1.2, 1.1)); expect(T.version).toBe(v + 1); T.off = true; T.look(place(701, 1.2, 1.1)); expect(T.at).toBe(-1);
  });
  it('gives the same answers from whichever side one comes', () => {
    const T = createSight(table, track), rnd = rng(8); let s = 60, turned = 0; for (let k = 0; k < 120; k++) {
      s = rnd() < 0.12 ? 30 + rnd() * 4300 : Math.max(20, Math.min(4400, s + (rnd() < 0.7 ? 1 : -1) * rnd() * 30)); const e = place(s, (rnd() - 0.5) * 20, 0.5 + rnd() * 4.5); T.look(e); const F = createSight(table, track); F.look(e); expect(F.at).toBe(T.at); if (T.at < 0) continue; turned++;
      expect(Buffer.compare(Buffer.from(T.things!.slice().buffer), Buffer.from(F.things!.slice().buffer))).toBe(0); expect(Buffer.compare(Buffer.from(T.around!.slice().buffer), Buffer.from(F.around!.slice().buffer))).toBe(0); expect(Buffer.compare(Buffer.from(T.blades!.slice().buffer), Buffer.from(F.blades!.slice().buffer))).toBe(0); for (let q = 0; q < 40; q++) { const l = Math.floor(rnd() * 11), i = Math.floor(rnd() * (1024 >> l)), j = Math.floor(rnd() * (1024 >> l)); expect(T.land(l, i, j)).toBe(F.land(l, i, j)); }
    } expect(turned).toBeGreaterThan(90);
  });
  it('knows beforehand what the next piece shows', () => {
    const T = createSight(table, track); for (const d of [1, 9]) for (let s = 400; s < 1200; s += LONG) { T.look(place(s + 8, d, 1.2)); const now = T.things!.slice(), wide = T.around!.slice(); for (const near of [-LONG, 0, LONG]) { T.look(place(s + 8 + near, d, 1.2)); const next = T.things!; let lost = 0; for (let w = 0; w < next.length; w++) if (next[w] & ~wide[w]) lost++; expect(lost).toBe(0); } expect(now.some((w, i) => (wide[i] & ~w) !== 0)).toBe(true); }
  });
  it('a square of land can be seen exactly where one of the smaller ones in it can be', () => {
    const T = createSight(table, track); for (const s of [200, 1600, 2600, 4000]) { T.look(place(s, 1, 1.3)); let seen = 0; for (let l = 1; l <= 10; l++) for (let j = 0; j < 1024 >> l; j += l < 4 ? 7 : 1) for (let i = 0; i < 1024 >> l; i++) { const any = [0, 1, 2, 3].some(k => T.land(l - 1, i * 2 + (k & 1), j * 2 + (k >> 1))); if (T.land(l, i, j) !== any) throw new Error(`level ${l}, ${i} ${j} from ${s} m`); if (any) seen++; } expect(seen).toBeGreaterThan(20); expect(T.land(10, 0, 0)).toBe(true); }
  });

  /** Random places in the rooms, and what the lines of sight find there although the table denies it. `wrong`: the table is asked for another place, to see that the lines find something at all. */
  function denied(seed: number, eyes: number, wrong = 0): string[] {
    const rnd = rng(seed), out: string[] = [], P = places(table.things, table.road); let asked = 0; for (let k = 0; k < eyes; k++) {
      const room = ROOMS[k % ROOMS.length], s = 25 + rnd() * 4380, d = mix(room.from, room.to, rnd()), base = place(s, d, 0), e: V3 = [base[0], Math.max(base[1] + mix(0.4, room.high, rnd()), Math.min(base[1] + room.high, land.height(base[0], base[2]) + 0.3)), base[2]], coarse = rnd() < 0.5; if (wrong) S.look(place((s + wrong) % 4300 + 40, 1, 1.2)); else S.look(e); if (S.at < 0) { out.push(`nothing known at ${s.toFixed(0)} m`); continue; } const tell = (what: string) => out.push(`${what} from metre ${s.toFixed(1)}, ${d.toFixed(1)} beside, ${(e[1] - base[1]).toFixed(1)} above${coarse ? ', coarse land' : ''}`);
      // things: more of those close by, for they matter most
      for (let q = 0; q < 90; q++) { const i = Math.floor(rnd() * table.things); if (bit(S.things!, i)) continue; const t = thing(i), far = Math.hypot(t.p[0] - e[0], t.p[2] - e[2]); if (far > 300 + 2500 * rnd() ** 2 && q % 8) { q -= rnd() < 0.7 ? 1 : 0; continue; } asked++; if (seesThing(e, i, coarse)) tell(`${t.name} ${i}, ${far.toFixed(0)} m away`); }
      for (let q = 0; q < 60; q++) { const a = rnd() * 6.283, r = 20 + 1800 * rnd() ** 2, x = e[0] + Math.cos(a) * r, z = e[2] + Math.sin(a) * r; if (Math.max(Math.abs(x), Math.abs(z)) > 2040) continue; const h = Math.max(...[0, 1].map(m => mesh(x, z, Math.max(0, Math.floor(Math.log2(r / 43.2))) + m))); if (h < -10) continue; if (!S.land(0, Math.floor((x + 16384) / 32), Math.floor((z + 16384) / 32)) && open(e, [x, h + 0.02, z], coarse)) tell(`land ${r.toFixed(0)} m away`); if (r < 330 && !S.grass(x, z, x, z) && open(e, [x, corner(x, z, 0) + 1.3, z], coarse)) tell(`grass ${r.toFixed(0)} m away`); }
      for (let q = 0; q < 12; q++) { const a = rnd() * 6.283, r = 2500 + 11000 * rnd(), x = e[0] + Math.cos(a) * r, z = e[2] + Math.sin(a) * r, h = corner(x, z, 5); if (Math.max(Math.abs(x), Math.abs(z)) < 2200 || h < -10) continue; if (!S.land(0, Math.floor((x + 16384) / 32), Math.floor((z + 16384) / 32)) && open(e, [x, h, z], coarse)) tell(`far land ${r.toFixed(0)} m away`); }
      for (let q = 0; q < 60; q++) { const m = 20 + rnd() * 4400, b = (rnd() - 0.5) * 7, p = place(m, b, 0.02); if (!S.road(m, m) && open(e, p, coarse)) tell(`road at ${m.toFixed(0)}`); if (S.hides(p[0], p[1], p[2], m) && open(e, [p[0], p[1] + 1.9, p[2]], coarse)) tell(`rider at ${m.toFixed(0)}`); }
      for (let q = 0; q < 30; q++) { const a = rnd() * 6.283, r = 60 + 14000 * rnd() ** 2, x = e[0] + Math.sin(a) * r, z = e[2] - Math.cos(a) * r; if (Math.max(Math.abs(x), Math.abs(z)) > 16000 || corner(x, z, 5) > -0.5 || land.raw(x, z) > -0.5) continue; if (!S.sea(a, 0.01) && open(e, [x, 0.6, z], coarse)) tell(`sea ${r.toFixed(0)} m away`); }
    } expect(P.end - P.sea).toBe(SECTORS); expect(asked).toBeGreaterThan(eyes * 30); return out;
  }
  // SIGHT=600 looks from more places, SEED=2 from others
  it('never denies what a line of sight finds: things, land, grass, road, riders, sea', () => { expect(denied(+(process.env.SEED ?? 1), +(process.env.SIGHT ?? 44))).toEqual([]); }, 600000);
  it('and these lines do find what a wrong table denies', () => { expect(denied(2, 6, 900).length).toBeGreaterThan(12); }, 120000);
  it('hides most of what lies before the lens', () => {
    const T = createSight(table, track); let seen = 0, all = 0, squares = 0; for (let s = 40; s < 4280; s += 40) { T.look(place(s, 1.2, 1.3)); for (let i = 0; i < table.things; i++) { all++; if (bit(T.things!, i)) seen++; } for (let j = 448; j < 576; j++) for (let i = 448; i < 576; i++) if (T.land(0, i, j)) squares++; }
    expect(seen / all).toBeLessThan(0.25); expect(squares / 106 / 16384).toBeLessThan(0.2);
  });
});

describe.skipIf(!there || !canServe)('the engine with that table', () => {
  it('draws less land and fewer things, and the same shadows', async () => {
    const b = await bench(['rider_a', 'rider_anim', 'board', 'wagon', 'van', 'pickup', 'grass', 'oak_a', 'oak_b', 'oak_c', 'shrubs', 'rocks', 'props'], undefined, undefined, null, undefined, /shade-/), { sight, terrain, scene } = b.engine.shared; expect(sight).not.toBeNull(); let fewer = 0, tris = 0;
    const look = async (s: number, off: boolean) => {
      sight!.off = off; b.frame(s, true); b.fake.calls.clear(); b.frame(s, true); const by = new Map<string, number>(); let tris = 0; for (const t of await scene.tally()) { by.set(`${t.view} ${t.model} ${t.lod}`, t.n); if (!t.view) tris += t.tris; }
      return { by, land: terrain.patches, tris, sum: (view: number) => [...by].reduce((n, [k, v]) => n + (k.startsWith(`${view} `) ? v : 0), 0) };
    };
    for (const s of [340, 900, 1600, 2300, 3100, 3700]) {
      const all = await look(s, true), some = await look(s, false); expect(sight!.at).toBeGreaterThanOrEqual(0); expect(some.sum(0)).toBeLessThan(all.sum(0)); expect(some.land).toBeLessThan(all.land); tris += some.tris / all.tris / 6; fewer += some.sum(0) / all.sum(0) / 6;
      for (const [k, n] of some.by) expect(n, k).toBeLessThanOrEqual(all.by.get(k) ?? 0); for (const view of [1, 2]) { expect(some.sum(view)).toBe(all.sum(view)); expect(all.sum(view)).toBeGreaterThan(0); }
    }
    expect(fewer).toBeLessThan(0.5); expect(tris).toBeLessThan(0.9); expect(b.errors).toEqual([]); b.engine.destroy();
  }, 120000);
  it('leaves out a car behind a hill, but not its shadow', async () => {
    const b = await bench(['rider_a', 'rider_anim', 'board', 'wagon', 'van', 'pickup']), { sight, scene, lib } = b.engine.shared, m = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]), eye = place(900, 1.2, 1.3); sight!.look(eye); let hidden = 0, seen = 0;
    for (let s = 60; s < 4200; s += 25) { const p = place(s, -1.9, 0); if (sight!.hides(p[0], p[1], p[2], s)) hidden++; else seen++; expect(sight!.hides(p[0], p[1] + 9, p[2], s)).toBe(false); } expect(hidden).toBeGreaterThan(60); expect(seen).toBeGreaterThan(3); for (let s = 860; s < 930; s += 5) { const p = place(s, 1, 0); expect(sight!.hides(p[0], p[1], p[2], s)).toBe(false); }
    const box = Float32Array.of(0.01, 0, 0, 0, 0, 0.01, 0, 0, 0, 0, 0.01, 0, 0, 0, 0, 1), { tris } = lib.models.get('wagon')!.lods[0], many = async (off: boolean) => { scene.begin(); scene.add({ model: 'wagon', m, prev: m, hidden: off }); scene.prepare(null!, Float32Array.from({ length: 24 }, (_, i) => (i % 4 === 3 ? 1 : 0)), [box, box], [true, true], [0, 0, 0], 1); const all = await scene.tally(); expect(all.filter(t => t.view && t.model === 'moving' && t.tris > 0).length).toBe(2); return all.filter(t => t.model === 'moving' && !t.view).reduce((n, t) => n + t.tris, 0); }; expect(await many(false)).toBeCloseTo(tris, 0); expect(await many(true)).toBe(0); b.engine.destroy();
  }, 60000);
});
