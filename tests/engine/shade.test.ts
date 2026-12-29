/** Shadows of what stands still: the files, what of them lies on the card while somebody rides, and the maps that are left for what moves. */
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { deflateSync } from 'node:zlib';
import { beforeAll, describe, expect, it } from 'vitest';
import { MOON, SUN } from '../../src/engine/evening.ts';
import type { Gpu } from '../../src/engine/gpu.ts';
import { patchGl } from '../../src/engine/gl/patch.ts';
import type { V3 } from '../../src/engine/math.ts';
import { ACROSS, AIR, AIR_U, AIR_V, AWAY, LEVELS, PAGE_U, PAGE_V, type Pages, type Shade, createFooting, createShade, fitBoxes, keyOf, openPages, packPages, readPage, shaded, standsOn, stays } from '../../src/engine/shade.ts';
import { GROUND_LIGHT, PAINTED, patch } from '../../src/engine/surface.ts';
import { F, FRAME_FLOATS } from '../../src/engine/wgsl/common.ts';
import { OBJECTS } from '../../src/engine/wgsl/objects.ts';
import { real } from '../game/world.ts';
import { bench, canServe } from './webgl.ts';

const world = join(import.meta.dirname, '../../public/assets/world'), file = (l: string) => join(world, `shade-${l}.bin`), there = existsSync(file('sun')) && existsSync(file('moon')), open = (l: string): Pages => { const b = readFileSync(file(l)); return openPages(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer); };
const soilOf = (f: (x: number, y: number) => number) => Uint8Array.from({ length: PAGE_U * PAGE_V }, (_, k) => f(k % PAGE_U, Math.floor(k / PAGE_U))), airOf = (f: (x: number, y: number, c: number) => number) => Uint8Array.from({ length: AIR_U * AIR_V * AIR.length }, (_, k) => { const p = Math.floor(k / AIR.length); return f(p % AIR_U, Math.floor(p / AIR_U), k % AIR.length); });

describe('files of shadows', () => {
  const pages = [{ level: 0, i: -8, j: 71, soil: soilOf((x, y) => (x * 7 + y * 31) % 256), air: null }, { level: 1, i: 3, j: -4, soil: soilOf(x => x), air: airOf((x, y, c) => (x * 3 + y * 5 + c * 60) % 256) }, { level: 2, i: 0, j: 0, soil: soilOf(() => 255), air: airOf(() => 255) }];
  it('give back every page to one shade of 64, and light and dark as they were', async () => {
    const p = openPages(packPages('0123456789abcdef', pages, b => deflateSync(b)).buffer as ArrayBuffer); expect(p.fit).toBe('0123456789abcdef'); expect(p.at.size).toBe(3); expect(p.at.get(keyOf(2, 0, 0))![1]).toBe(0);                 // all in the light: not a byte
    for (const q of pages) { const r = (await readPage(p, q.level, q.i, q.j))!; for (const [a, b] of [[q.soil, r.soil], [q.air, r.air]] as const) { expect(b === null).toBe(a === null); if (a) { expect(b!.length).toBe(a.length); let worst = 0; for (let k = 0; k < a.length; k++) worst = Math.max(worst, a[k] === 0 || a[k] === 255 ? Math.abs(a[k] - b![k]) * 9 : Math.abs(a[k] - b![k])); expect(worst).toBeLessThanOrEqual(6); } } }
    expect(await readPage(p, 0, 0, 0)).toBeNull();
  });
  it('are refused when they are something else or not whole', () => { const b = packPages('0123456789abcdef', pages, x => deflateSync(x)); expect(() => openPages(new ArrayBuffer(10))).toThrow(); expect(() => openPages(new TextEncoder().encode('<!doctype html><title>Not found</title>').buffer as ArrayBuffer)).toThrow(); expect(() => openPages(b.slice(0, b.length - 5).buffer as ArrayBuffer)).toThrow(/short/); });
});

/** A card that keeps what is written to it, and a reader that does what the shader does (shadeOver, without its smaller pictures). */
function card() {
  const soil = LEVELS.map(() => new Uint8Array(PAGE_U * 4 * PAGE_V * 4)), air = [0, 1, 2, 3].map(() => new Uint8Array(AIR_U * 4 * AIR_V * 4 * 4)), writes: { layer: number; x: number; y: number }[] = []; let made = 0;
  const g = { device: { createTexture: (d: { format: string; label: string }) => ({ format: d.format, n: made++ }) }, queue: { writeTexture(to: { texture: { format: string }; mipLevel?: number; origin: number[] }, from: ArrayBuffer, l: { bytesPerRow: number }, size: number[]) {
    const [x, y, z] = to.origin, ground = to.texture.format === 'r8unorm', each = ground ? 1 : 4, wide = (ground ? PAGE_U : AIR_U) * 4 * each, px = new Uint8Array(from); if (to.mipLevel) return; if (ground) writes.push({ layer: z, x: x / PAGE_U, y: y / PAGE_V });
    for (let r = 0; r < size[1]; r++) (ground ? soil : air)[z].set(px.subarray(r * l.bytesPerRow, r * l.bytesPerRow + size[0] * each), (y + r) * wide + x * each);
  } } } as unknown as Gpu;
  /** Layer that is read at a place, and what it says there; null beyond all of them. */
  const read = (frame: Float32Array, u: number, v: number): [number, number] | null => { for (const [k, L] of LEVELS.entries()) { const r = frame.subarray(F.shade + k * 4); if (u <= r[0] || v <= r[1] || u >= r[2] || v >= r[3]) continue; const W = PAGE_U * 4, H = PAGE_V * 4; return [k, soil[k][((Math.floor(v / L.v) % H + H) % H) * W + (Math.floor(u / L.u) % W + W) % W]]; } return null; };
  return { g, writes, read, air };
}
const later = () => new Promise(ok => setTimeout(ok, 2)), settle = async (s: Shade, step: () => void) => { let n = 0; do { step(); await later(); } while (s.missing && ++n < 400); step(); return n; };
/** Pages everywhere around the middle of the world, each with a shade of its own; some fine ones and one coarse one are not there. */
const shadeOf = (level: number, i: number, j: number) => 20 + (level * 61 + i * 37 + j * 53 & 127);
function made(): Pages {
  const list = []; for (const [level, n] of [[0, 9], [1, 6], [2, 4]] as const) for (let i = -n; i < n; i++) for (let j = -n; j < n; j++) { if ((level === 0 && i % 3 === 0) || (level === 1 && i === 2) || (level === 2 && i === 3)) continue; const s = shadeOf(level, i, j); list.push({ level, i, j, soil: soilOf(() => s), air: level ? airOf(() => s) : null }); } return openPages(packPages('0123456789abcdef', list, b => deflateSync(b, { level: 1 })).buffer as ArrayBuffer);
}
const eyeAt = (u: number, v: number): V3 => [u * ACROSS[0] + v * AWAY[0], 3, u * ACROSS[1] + v * AWAY[1]], NO = async () => { throw new Error('there is no such file'); }, only = (bytes: () => Promise<ArrayBuffer>) => ({ bytes, has: () => true, json: NO });

describe('the layers around the lens', () => {
  it('hold what the file says, the coarser one where a finer page is missing, and never tell of a place that is not written', async () => {
    const book = made(), c = card(), s = createShade(c.g, only(NO), book), frame = new Float32Array(FRAME_FLOATS); await s.light('sun'); let u = -40, v = -30; const look: V3 = [AWAY[0], 0, AWAY[1]];
    s.update(frame, eyeAt(u, v), look, 1 / 60, true); expect(c.read(frame, u, v)).toBeNull();                                      // nothing is unpacked yet
    let seen = [0, 0, 0], most = 0; for (let n = 0; n < 900; n++) {
      v += 0.09; u += 0.04; const before = c.writes.length; s.update(frame, eyeAt(u, v), look, 1 / 60, n < 3); if (n > 120) most = Math.max(most, c.writes.length - before); if (n % 3 === 0) await later();
      for (let q = 0; q < 14; q++) {
        const a = u + (q * 37 % 90) - 45, b = v + (q * 53 % 110) - 45, r = c.read(frame, a, b); if (!r) continue; seen[r[0]]++; const L = LEVELS[r[0]], i = Math.floor(a / (PAGE_U * L.u)), j = Math.floor(b / (PAGE_V * L.v)); let k = r[0]; const has = (k: number, i: number, j: number) => book.at.has(keyOf(k, i, j));
        let x = i, y = j; while (!has(k, x, y)) { k++; x = Math.floor(x / 4); y = Math.floor(y / 4); expect(k).toBeLessThan(3); } if (k === r[0]) expect(Math.abs(r[1] - shadeOf(k, x, y))).toBeLessThanOrEqual(6);
        else { const G = LEVELS[k], du = (a / (PAGE_U * G.u) % 1 + 1) % 1, dv = (b / (PAGE_V * G.v) % 1 + 1) % 1; if (Math.min(du, dv, 1 - du, 1 - dv) > 0.05) expect(Math.abs(r[1] - shadeOf(k, x, y))).toBeLessThanOrEqual(6); }
      }
    }
    expect(most).toBe(1); expect(seen[0]).toBeGreaterThan(1500); expect(seen[1]).toBeGreaterThan(300);
  });
  it('begin with the coarse ones after a leap, which are there for all of the picture at once', async () => {
    const c = card(), s = createShade(c.g, only(NO), made()), frame = new Float32Array(FRAME_FLOATS); await s.light('sun'); await settle(s, () => s.update(frame, eyeAt(10, 10), [1, 0, 0], 1 / 60, true)); c.writes.length = 0; const leap = () => s.update(frame, eyeAt(-90, 80), [-1, 0, 0], 1 / 60, true); expect(await settle(s, leap)).toBeLessThan(60);
    const order = c.writes.map(w => w.layer); expect(order.lastIndexOf(2)).toBeLessThan(order.indexOf(0)); for (const [k, m] of [[0, 8], [1, 60], [2, 250]]) { const r = frame.subarray(F.shade + k * 4, F.shade + k * 4 + 4); expect(r[0], `layer ${k}`).toBeLessThan(-90 - m); expect(r[1]).toBeLessThan(80 - m); expect(r[2]).toBeGreaterThan(-90 + m); expect(r[3]).toBeGreaterThan(80 + m); }
  });
  it('say nothing while there is no file for this light, and go on when it has come', async () => {
    let give!: (b: ArrayBuffer) => void; const c = card(), pages = made(), s = createShade(c.g, only(() => new Promise(ok => { give = ok; })), pages), frame = new Float32Array(FRAME_FLOATS), step = () => s.update(frame, eyeAt(5, 5), [1, 0, 0], 1 / 60, false); await s.light('sun'); await settle(s, step); expect(c.read(frame, 5, 5)).not.toBeNull();
    void s.light('moon'); step(); expect(c.read(frame, 5, 5)).toBeNull(); give(pages.file.slice().buffer as ArrayBuffer); await later(); await settle(s, step); expect(c.read(frame, 5, 5)).not.toBeNull();
    const broken = createShade(card().g, only(NO), pages); await broken.light('moon'); broken.update(frame, eyeAt(5, 5), [1, 0, 0], 1 / 60, true); expect(c.read(frame, 5, 5)).toBeNull();
  });
});

describe('the ground below somebody who moves', () => {
  const rise = SUN[1] / Math.hypot(SUN[0], SUN[2]);
  it('is as high as it is, and the light comes down on it as far away as it slopes', () => {
    for (const slope of [-0.05, 0, 0.1, 0.5]) { const f = createFooting((x, z) => 7 + slope * (x * AWAY[0] + z * AWAY[1])), [low, fall] = f(3, 8, 4, rise); expect(low).toBeCloseTo(7 + slope * (3 * AWAY[0] + 4 * AWAY[1]), 6); expect(fall).toBeCloseTo(1 / (rise + slope), 1); }
    expect(createFooting((x, z) => -0.2 * (x * AWAY[0] + z * AWAY[1]))(0, 1, 0, rise)[1]).toBeGreaterThan(60);                    // it falls away faster than the light: nowhere
  });
  it('fits into one number', () => { const f32 = new Float32Array(1); for (const y of [-3, 0, 41.37, 361.2]) for (const l of [1.5, 10.4, 40, 200]) { f32[0] = standsOn(y, l); const w = f32[0], low = Math.floor(w) / 64 - 64, fall = (w - Math.floor(w)) * 64; expect(Math.abs(low - y)).toBeLessThan(0.02); expect(Math.abs(fall - Math.min(l, 63.75))).toBeLessThan(0.2); } });
});

describe('the maps of what moves', () => {
  const size = 1024, depth = 900, make = (casters: { c: V3; r: number }[], light: V3 = SUN) => { const boxes = [0, 1].map(() => new Float32Array(16)), frame = new Float32Array(FRAME_FLOATS), on = fitBoxes(casters, [0, 2, 0], [0, 0, 1], light, boxes, frame, size, depth); return { boxes, frame, on }; };
  it('are as large as those who throw shadows, wherever the light stands, and what shaders ask agrees with what is drawn', () => {
    for (const light of [SUN, MOON]) {
      const near = [{ c: [1, 1, 3] as V3, r: 1.5 }, { c: [-3, 1, 7] as V3, r: 1.5 }], ahead = [{ c: [2, 1, 40] as V3, r: 2.7 }, { c: [-1, 0, 70] as V3, r: 1.5 }], { boxes, frame, on } = make([...near, ...ahead, { c: [0, 1, 200], r: 1.5 }, { c: [5, 1, -60], r: 1.5 }, { c: [0, 60, 30], r: 30 }], light); expect(on).toEqual([true, true]);
      for (const [k, list] of [near, ahead].entries()) {
        const m = boxes[k], at = (p: V3) => [0, 1, 2].map(r => m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]); for (const { c, r } of list) for (let q = 0; q < 40; q++) { const a = q * 2.4, h = 1 - 2 * (q + 0.5) / 40, w = Math.sqrt(1 - h * h), p: V3 = [c[0] + r * w * Math.cos(a), c[1] + r * h, c[2] + r * w * Math.sin(a)], [x, y, z] = at(p); expect(Math.max(Math.abs(x), Math.abs(y))).toBeLessThan(0.985); expect(z).toBeGreaterThan(0); }
        // shadeSeen and shadeCast
        const p: V3 = [2, 0.5, 11], u = p[0] * ACROSS[0] + p[2] * ACROSS[1], v = p[0] * AWAY[0] + p[2] * AWAY[1], l = Math.hypot(light[0], light[2]), s = [u, l * p[1] + light[1] * v, l * v - light[1] * p[1]], b = frame.subarray(F.shade + 12 + k * 4), t = frame.subarray(F.shade + 20 + k * 4), [x, y, z] = at(p); expect((s[0] - b[0]) * b[2]).toBeCloseTo(x, 4); expect((s[1] - b[1]) * b[3]).toBeCloseTo(y, 4); expect((s[2] - t[0]) * t[2]).toBeCloseTo(z, 5);
      }
      expect(1 / frame[F.shade + 12 + 2]).toBeLessThan(6);
    }
  });
  it('are not there when nobody is', () => { const { frame, on } = make([]); expect(on).toEqual([false, false]); for (const k of [3, 4]) expect(Math.abs((0 - frame[F.shade + k * 4]) * frame[F.shade + k * 4 + 2])).toBeGreaterThan(1); const only = make([{ c: [0, 1, 50], r: 2 }]); expect(only.on).toEqual([false, true]); });
});

describe('the shaders of the light way', () => {
  it('ask the layers where they asked for all things in the shadow maps, and only then', () => {
    const was = patch(OBJECTS), now = patch(OBJECTS, true); expect(was).not.toContain('shadeOver'); expect(was).toContain('fn z_sunAt('); expect(now).toContain('shadeOn(q, select(n, v, leaf), at, px, leaf, land.g)'); expect(now).not.toContain('fn z_sunAt('); expect(now).not.toContain('prevViewProj *'); expect(patchGl(now)).toContain('fn insts_at(');
    expect(() => shaded('fn other() {}')).toThrow(/shade\.ts/);
  });
  it('tell the ground its shade where it is drawn, and what is painted of it then knows nothing of light', () => {
    const was = patch(GROUND_LIGHT), now = patch(GROUND_LIGHT, true), painted = patch(PAINTED, true); expect(was).not.toContain('shadeOver'); expect(was).toContain('const BAKED = false;'); expect(now).toContain('let vis = shadeOver(q'); expect(now.match(/fn groundShade\(/g)!.length).toBe(1); for (const c of [now, painted]) { expect(c).toContain('const BAKED = true;'); expect(c).not.toContain('const BAKED = false;'); } expect(painted).toContain('if (!BAKED && view.more.y > 0.0)');
  });
  it('leave out what can be carried away, what turns, and what lies flat', () => { for (const n of ['cone', 'delineator', 'windpump_rotor', 'turbine_rotor', 'pebbles_a']) expect(stays(n), n).toBe(false); for (const n of ['oak_a', 'guardrail', 'haybale', 'wagon', 'wagon/wheel_fl', 'fan_a', 'bridge', 'farmhouse']) expect(stays(n), n).toBe(true); });
});

it('the baked shadows still fit the world: after a change of what stands where, run tools/bake-shade.mjs', async () => {
  // @ts-expect-error plain script without types
  const { check } = await import('../../tools/bake-shade.mjs') as { check(): Promise<string[]> }; expect(await check()).toEqual([]);
});

describe.skipIf(!there)('the baked shadows', () => {
  it('come out the same when they are baked again', async () => {
    // @ts-expect-error plain script without types
    const { finish } = await import('../../tools/bake-shade.mjs'), { createCast, createHills } = await import('../../tools/shade-cast.ts'), assets = join(world, '..'), cast = await createCast(assets), hills = await createHills(assets, cast.surface);
    for (const [light, level, i, j] of [['sun', 0, -15, 44], ['moon', 0, -15, 43], ['sun', 1, -4, 12]] as const) {
      const raw = cast.page(light, level, i, j), p = finish(hills, level, i, j, raw.soil, raw.air), now = (await readPage(openPages(packPages('0123456789abcdef', [p], b => deflateSync(b)).buffer as ArrayBuffer), level, i, j))!, was = (await readPage(open(light), level, i, j))!; expect(cast.work.drawn).toBeGreaterThan(500);
      for (const [a, b] of [[now.soil, was.soil], [now.air, was.air]] as const) { let off = 0; for (let k = 0; k < (a?.length ?? 0); k++) off += Math.abs(a![k] - b![k]); expect(off / (a?.length || 1), `${light} ${level} ${i} ${j}`).toBeLessThan(0.5); }
    }
  }, 60000);
  it.skipIf(!real)('know all of the road and what is beside it', () => { for (const l of ['sun', 'moon']) { const p = open(l); for (let s = 0; s <= real!.length; s += 4) for (const d of [-14, 0, 14]) { const r = real!.at(s), x = r.x + r.rx * d, z = r.z + r.rz * d, u = x * ACROSS[0] + z * ACROSS[1], v = x * AWAY[0] + z * AWAY[1]; for (const [k, L] of LEVELS.entries()) expect(p.at.has(keyOf(k, Math.floor(u / (PAGE_U * L.u)), Math.floor(v / (PAGE_V * L.v)))), `${l} ${k} at ${s}, ${d}`).toBe(true); } } });
});

describe.skipIf(!there || !canServe)('the whole light way', () => {
  const MODELS = ['rider_a', 'rider_anim', 'board', 'wagon', 'van', 'pickup', 'grass', 'oak_a', 'oak_b', 'oak_c', 'shrubs', 'rocks', 'props'], ride = async (without: RegExp | null) => {
    const b = await bench(MODELS, undefined, 2, null, undefined, without), { scene } = b.engine.shared, { begin } = scene; scene.begin = () => { begin(); const p = b.track.at(326), m = Float32Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, p.x, p.y, p.z, 1); scene.add({ model: 'wagon', m, prev: m, lod: 0 }); };
    for (let i = 0; i < 60; i++) { b.frame(312 + i * 0.05, i === 0); await new Promise(ok => setTimeout(ok, 3)); } const shadows = (await scene.tally()).filter(o => o.view > 0); b.fake.reset(); b.frame(315.1); b.frame(315.2); const calls = b.fake.sum(); return { b, shadows, calls };
  };
  it('draws only what moves into the shadow maps, and without the files everything, as before', async () => {
    const now = await ride(null), was = await ride(/shade-/); expect(now.b.errors).toEqual([]); expect(was.b.errors).toEqual([]); expect(now.b.engine.shared.surface.baked).toBe(true); expect(was.b.engine.shared.surface.baked).toBe(false); expect(was.b.engine.shared.shade).toBeNull();
    expect(now.shadows.filter(o => o.model !== 'cone' && o.model !== 'moving')).toEqual([]); expect(now.shadows.some(o => o.model === 'moving' && o.tris > 0)).toBe(true); expect(new Set(was.shadows.map(o => o.model)).has('oak_a')).toBe(true); expect(now.calls).toBeLessThan(was.calls); expect(now.b.engine.shared.shade!.missing).toBe(0);
    // under the oaks the layers are there for the road before the lens
    const f = (now.b.engine.shared.scene.footing!)(now.b.track.at(320).x, now.b.track.at(320).y, now.b.track.at(320).z); expect(Math.abs(f[0] - now.b.track.at(320).y)).toBeLessThan(0.1); expect(f[1]).toBeGreaterThan(3); expect(f[1]).toBeLessThan(60); now.b.engine.destroy(); was.b.engine.destroy();
  }, 90000);
});
