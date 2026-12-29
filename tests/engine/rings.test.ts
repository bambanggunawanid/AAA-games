/** Ground that is painted once (src/engine/rings.ts): the right strips at the right time, and what the shaders ask for. */
import { join } from 'node:path';
import sharp from 'sharp';
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import { LEVELS, MIDDLE, STEP, TEXELS, type Field, budget, createField, painter, pieces } from '../../src/engine/rings.ts';
import { type V3, v3 } from '../../src/engine/math.ts';
import { GBUFFER, GROUND } from '../../src/engine/wgsl/gbuffer.ts';
import { real } from '../game/world.ts';
import { type Bench, assets, bench, canServe } from './webgl.ts';

const SIZE = 768, RIM = 24;
/** What a graphics card would hold: for every place of a picture the texel of the world that was painted there last. */
function card(size = SIZE) {
  const held = TEXELS.map(() => new Int32Array(size * size * 2).fill(1e9));
  return {
    held,
    /** Paints what is asked for, as rings.ts does, and says how many texels that were. */
    paint(f: Field, most: number): number {
      let n = 0; const by = TEXELS.map(() => 0); for (const s of f.next(most)) for (const q of pieces(s, size)) { expect(++by[s.ring], 'the painter has sixteen places for each ring').toBeLessThanOrEqual(16); n += q.w * q.h; for (let j = 0; j < q.h; j++) for (let i = 0; i < q.w; i++) { const o = ((q.pz + j) * size + q.px + i) * 2; held[s.ring][o] = q.x + i; held[s.ring][o + 1] = q.z + j; } } return n;
    },
    /** Texels that would be shown, or touched by a slanted look, although something else was painted there. Every seventh is looked at, and the border whole. */
    wrong(f: Field): number {
      let bad = 0; TEXELS.forEach((t, k) => {
        const [x, z, w, h] = f.use.subarray(k * 4, k * 4 + 4); if (w <= 0 || h <= 0) return; const x0 = Math.floor((x - w) / t) - RIM + 1, x1 = Math.ceil((x + w) / t) + RIM - 1, z0 = Math.floor((z - h) / t) - RIM + 1, z1 = Math.ceil((z + h) / t) + RIM - 1;
        const look = (i: number, j: number) => { const o = ((((j % size) + size) % size) * size + (((i % size) + size) % size)) * 2; if (held[k][o] !== i || held[k][o + 1] !== j) bad++; };
        for (let j = z0; j < z1; j++) for (let i = x0; i < x1; i += j === z0 || j === z1 - 1 ? 1 : 7) look(i, j); for (let j = z0; j < z1; j++) look(x1 - 1, j);
      }); return bad;
    },
  };
}
/** The lens of a ride along the real road, looking a little ahead. */
const lens = (s: number): { eye: V3; ahead: V3 } => { const a = real!.at(s - 2.8), b = real!.at(s + 9); return { eye: [a.x, a.y + 1.2, a.z], ahead: v3.norm([b.x - a.x, b.y - a.y - 0.4, b.z - a.z]) }; };

describe('rings of painted ground', () => {
  it.skipIf(!real)('show nothing that was not painted for that very place, at full speed and through the hairpins', () => {
    const f = createField(SIZE), c = card(); let first = true;
    for (const [from, to] of [[700, 760], [1540, 1580], [1660, 1690], [2500, 2560]]) for (let s = from; s < to; s += 30 / 60) { const { eye, ahead } = lens(s); f.place(eye, ahead); if (first) expect(c.paint(f, Infinity)).toBe(SIZE * SIZE * TEXELS.length); else c.paint(f, budget(f.missing, 1 / 60)); first = false; expect(c.wrong(f), `at ${s}`).toBe(0); }
  });
  it.skipIf(!real)('paint few texels while one rides, never many at once, and always in time', () => {
    for (const [v, fps, mean, peak] of [[25, 60, 18e3, 55e3], [25, 30, 36e3, 110e3]]) {
      const f = createField(SIZE); { const { eye, ahead } = lens(60); f.place(eye, ahead); f.next(Infinity); } const wide = f.use[2]; let sum = 0, most = 0, n = 0, less = 0;
      for (let s = 60; s < 4100; s += v / fps) { const { eye, ahead } = lens(s); f.place(eye, ahead); let p = 0; for (const q of f.next(budget(f.missing, 1 / fps))) p += (q.x1 - q.x0) * (q.z1 - q.z0); sum += p; most = Math.max(most, p); n++; TEXELS.forEach((t, k) => { if (Math.min(f.use[k * 4 + 2], f.use[k * 4 + 3]) / t < wide / TEXELS[0] - 0.5) less++; }); }
      expect(sum / n).toBeLessThan(mean); expect(most).toBeLessThanOrEqual(peak); expect(less / n).toBeLessThan(fps > 30 ? 0.0001 : 0.01);
    }
    const f = createField(SIZE);
    // standing still, also with a trembling hand at the border of a step, costs nothing
    const { eye, ahead } = lens(1000); f.place(eye, ahead); f.next(Infinity); let idle = 0; for (let i = 0; i < 200; i++) { f.place([eye[0] + Math.sin(i) * 0.05, eye[1], eye[2] + Math.cos(i * 1.7) * 0.05], v3.norm([ahead[0] + Math.sin(i * 0.9) * 0.006, ahead[1], ahead[2]])); idle += f.next(Infinity).length; } expect(idle).toBeLessThanOrEqual(TEXELS.length);
  });
  it.skipIf(!real)('move with the lens and not in steps, so that no border jumps', () => {
    const f = createField(SIZE); let was: Float32Array | null = null; for (let s = 1500; s < 1720; s += 0.25) { const { eye, ahead } = lens(s); f.place(eye, ahead); f.next(Infinity); if (was) TEXELS.forEach((t, k) => { for (let i = 0; i < 2; i++) expect(Math.abs(f.use[k * 4 + i] - was![k * 4 + i]), `ring ${k} at ${s}`).toBeLessThan(0.3 + 0.36 * SIZE * t * 0.05); for (let i = 2; i < 4; i++) { expect(f.use[k * 4 + i]).toBeCloseTo(was![k * 4 + i], 3); expect(f.use[k * 4 + i]).toBeGreaterThan(0.42 * SIZE * t); } }); was = f.use.slice(); }
  });
  it('lie ahead of the lens, wherever it looks, and still hold what is right behind it', () => {
    for (let a = 0; a < 6.28; a += 0.13) { const f = createField(SIZE), d: V3 = [Math.sin(a), -0.1, Math.cos(a)]; f.place([123.4, 50, -987.6], d); f.next(Infinity); TEXELS.forEach((t, k) => { const [x, z, w, h] = f.use.subarray(k * 4, k * 4 + 4), inside = (r: number, side: number) => Math.abs(123.4 + Math.sin(a + side) * r - x) < w && Math.abs(-987.6 + Math.cos(a + side) * r - z) < h; for (const side of [-0.7, 0, 0.7]) expect(inside(SIZE * t * 0.55, side), `ring ${k}, ${a.toFixed(2)}, ${side}`).toBe(true); expect(inside(SIZE * t * 0.04, Math.PI)).toBe(true); }); }
  });
  it('fill up within a few pictures after a jump, never too much at once, what lies ahead first', () => {
    const f = createField(SIZE), c = card(); f.place([0, 0, 0], [0, 0, 1]); let n = 0; for (; f.missing > 0; n++) { f.place([0, 0, 0], [0, 0, 1]); const p = budget(f.missing, 1 / 60); expect(c.paint(f, p)).toBeLessThanOrEqual(p); expect(c.wrong(f)).toBe(0); if (!n) { const [, z, , h] = f.use; expect(z + h).toBeGreaterThan(20); } } expect(n).toBeLessThanOrEqual(12);
    // twenty metres farther on most of it is still good
    f.place([12, 0, 16], [0, 0, 1]); expect(f.missing).toBeLessThan(SIZE * SIZE * TEXELS.length * 0.35); f.next(Infinity); f.forget(); expect(f.missing).toBe(SIZE * SIZE * TEXELS.length); expect([...f.use].filter((_, i) => i % 4 > 1).every(v => v < 0)).toBe(true);
  });
  it('are cut where their picture wraps around, and every smaller level of a strip has whole texels', () => {
    for (const s of [{ ring: 0, x0: -64, z0: 700 - 700 % STEP, x1: 32, z1: 1536 }, { ring: 1, x0: 768, z0: -768, x1: 1536, z1: 0 }]) {
      const seen = new Set<string>(); let n = 0; for (const q of pieces(s, SIZE)) { expect(q.px).toBeGreaterThanOrEqual(0); expect(q.px + q.w).toBeLessThanOrEqual(SIZE); expect(q.pz + q.h).toBeLessThanOrEqual(SIZE); for (const v of [q.px, q.pz, q.w, q.h]) expect(v % 8).toBe(0); expect((((q.x % SIZE) + SIZE) % SIZE)).toBe(q.px); n += q.w * q.h; for (let z = q.z; z < q.z + q.h; z += 8) for (let x = q.x; x < q.x + q.w; x += 8) seen.add(`${x} ${z}`); }
      expect(n).toBe((s.x1 - s.x0) * (s.z1 - s.z0)); expect(seen.size).toBe(n / 64);
    }
  });
});

describe.skipIf(!canServe)('the painter on WebGL', () => {
  let b: Bench; const layouts: { bindGroupLayouts: { label: string; entries: GPUBindGroupLayoutEntry[] }[] }[] = [], ride = (from: number, to: number, step: number, cut = false) => { for (let s = from, i = 0; s < to; s += step, i++) b.frame(s, cut && !i); };
  beforeAll(async () => { b = await bench(['rider_a', 'rider_anim', 'board', 'wagon', 'van', 'pickup', 'grass', 'oak_a', 'rocks', 'props'], undefined, 2, null, g => { const make = g.device.createPipelineLayout; g.device.createPipelineLayout = d => { layouts.push(d as never); return make(d); }; }); }, 60000); afterAll(() => b?.engine.destroy());
  it('asks for no more pictures in a stage than WebGPU allows, which the stand-in for it would not notice', () => {
    expect(layouts.length).toBeGreaterThan(20); const count = (l: (typeof layouts)[0], stage: number) => l.bindGroupLayouts.flatMap(g => [...g.entries]).filter(e => e.texture && e.visibility & stage).length, names = (l: (typeof layouts)[0]) => l.bindGroupLayouts.map(g => g.label).join(', ');
    for (const l of layouts) for (const stage of [1, 2]) expect(count(l, stage), names(l)).toBeLessThanOrEqual(16); const own = layouts.filter(l => l.bindGroupLayouts.some(g => /^(rings|strip)$/.test(g.label))); expect(own.length).toBe(4); for (const l of own) for (const stage of [1, 2]) expect(count(l, stage), `${names(l)}`).toBeLessThanOrEqual(16);
  });
  it('has a frame with both pictures for every ring and level', () => {
    b.fake.loud = true; b.engine.rings!.rush(); b.frame(690, true); b.fake.loud = false; const G = b.fake.gl, frames = new Map<unknown, { at: Map<number, unknown[]>; draws: unknown }>(); let now: unknown = null;
    for (const [k, a] of b.fake.log) { if (k === 'bindFramebuffer' && a[0] === G.FRAMEBUFFER) now = a[1]; if (k === 'framebufferTextureLayer') { let f = frames.get(now); if (!f) frames.set(now, f = { at: new Map(), draws: null }); f.at.set(a[1] as number, a.slice(2)); } if (k === 'drawBuffers' && frames.has(now)) frames.get(now)!.draws = a[0]; }
    const both = [...frames.values()].filter(f => f.at.has(G.COLOR_ATTACHMENT1)); expect(both.length).toBe(TEXELS.length * LEVELS - 1); const places = new Set<string>(); for (const f of both) { const [t0, m0, l0] = f.at.get(G.COLOR_ATTACHMENT0)!, [t1, m1, l1] = f.at.get(G.COLOR_ATTACHMENT1)!; expect(t0).not.toBe(t1); expect([m0, l0]).toEqual([m1, l1]); expect(f.draws).toEqual([G.COLOR_ATTACHMENT0, G.COLOR_ATTACHMENT1]); places.add(`${m0} ${l0}`); } expect(places.size).toBe(both.length); expect(places.has('0 0'), 'this one was tried while loading').toBe(false);
  });
  it('fills the rings after a jump over a few pictures, and then paints strips only', () => {
    const r = b.engine.rings!; r.forget(); b.frame(700, true); const first = r.painted; expect(first).toBeGreaterThan(300e3); expect(first).toBeLessThan(budget(1e9, 0) * 1.34); let n = 1; for (; r.missing > 0 && n < 20; n++) { b.frame(700 + n * 0.4); expect(r.painted).toBeLessThan(budget(1e9, 0) * 1.34); } expect(n).toBeLessThan(12);
    let sum = 0, most = 0; for (let i = 0; i < 120; i++) { b.frame(706 + i * 0.4); sum += r.painted; most = Math.max(most, r.painted); } expect(sum / 120).toBeLessThan(35e3); expect(most).toBeLessThanOrEqual(budget(0, 1 / 60) * 1.34); expect(b.errors).toEqual([]);
  });
  it('draws both pictures at once into frames that stay, never reads what it paints, and says so itself', () => {
    const G = b.fake.gl; ride(760, 772, 0.4); b.fake.reset(); b.fake.loud = true; ride(772, 800, 0.4); b.fake.loud = false; const calls = b.fake.calls; expect(calls.get('createFramebuffer') ?? 0).toBe(0); expect(b.fake.made).toBe(0); expect(b.fake.loops).toBe(0);
    // every strip comes in all its levels, each half as wide as the one before
    let frame: unknown = null; const at: number[][][] = []; for (const [k, a] of b.fake.log) { if (k === 'bindFramebuffer') { frame = a[1]; at.push([]); } if (k === 'viewport') at[at.length - 1]?.push(a as number[]); } void frame;
    const strips = at.filter(v => v.length > 1).map(v => v.slice(1)); expect(strips.length).toBeGreaterThan(20); expect(strips.length % LEVELS).toBe(0); for (let i = 0; i < strips.length; i += LEVELS) for (let m = 1; m < LEVELS; m++) expect(strips[i + m]).toEqual(strips[i].map(v => v.map(x => x / 2 ** m))); expect(G).toBeTruthy();
  });
  it('paints everything at once for stills, and nothing anew when the light changes, for its shadows are read where the ground is drawn', async () => { const r = b.engine.rings!; b.frame(2000, true); expect(r.missing).toBeGreaterThan(0); await b.engine.settle(); b.frame(2000); expect(r.missing).toBe(0); expect(b.engine.shared.surface.baked).toBe(true); b.engine.night = true; expect(r.missing).toBe(0); b.engine.night = false; });
  it('paints all of it anew when the light changes where no file tells the shadows', async () => { const x = await bench(['rider_a', 'rider_anim', 'board'], undefined, 2, null, undefined, /shade-/), r = x.engine.rings!; r.rush(); x.frame(2000, true); expect(r.missing).toBe(0); x.engine.night = true; expect(r.missing).toBe(768 * 768 * TEXELS.length); x.engine.destroy(); }, 60000);
  it('looks the ground up instead of working it out: whoever draws it has no tiles, and most of its reads lie behind a question', () => {
    const all = b.fake.shaders.map(s => s.code), reads = (c: string) => (c.match(/\btexture(Grad|Lod)?\(|texelFetch\(/g) ?? []).length, drawn = all.filter(c => c.includes('GOut groundLight(') && !c.includes('gl_Position')), painted = all.filter(c => /out vec4 _fs2p_location1;/.test(c));
    expect(drawn.length).toBe(2); expect(painted.length).toBe(2); for (const c of drawn) { expect(c).not.toMatch(/_group_2_binding_[78]_fs/); expect(reads(c)).toBeLessThan(27); }                       // tilesA, tilesN
    // what the road reads without any question: the first picture of a ring, inside of its loop. All the rest stands two steps in or in another function
    const road = drawn.find(c => c.includes('stripe('))!, main = road.slice(road.indexOf('void main()')); expect(main.match(/^ {4}\S.*\btexture\w*\(/gm)).toBeNull(); expect(road.match(/vnoise\(\(/g)!.length).toBe(2);
  });
});

describe.skipIf(!canServe)('without a painter', () => {
  it('the ride goes on over plainer ground, whether the driver refuses its shaders or cannot draw two pictures at once', async () => {
    const say = vi.spyOn(console, 'warn').mockImplementation(() => { /* said on purpose */ }); try { for (const way of ['shaders', 'pictures']) {
      const x = await bench(['rider_a', 'rider_anim', 'board', 'wagon', 'van', 'pickup', 'grass', 'oak_a'], undefined, 2, way === 'shaders' ? /out vec4 _fs2p_location1;/ : null, g => { if (way === 'pictures') g.gl!.both = () => false; });
      x.fake.reset(); x.frame(300, true); for (let i = 0; i < 4; i++) x.frame(300 + i); expect(x.engine.rings!.painted, way).toBe(0); expect(x.fake.calls.get('blitFramebuffer')).toBe(5); expect(x.fake.calls.get('drawElements')).toBeGreaterThan(5); expect(say.mock.calls.some(c => /without its rings/.test(String(c[0])))).toBe(true); expect(x.errors.length).toBe(way === 'shaders' ? 2 : 0); say.mockClear(); x.engine.destroy();
    } } finally { say.mockRestore(); }
  }, 60000);
});

describe('the shaders of the ground', () => {
  it.skipIf(!canServe)('know the middle colours of the tiles as they are in their files', async () => {
    const linear = Float64Array.from({ length: 256 }, (_, v) => (v / 255 <= 0.04045 ? v / 255 / 12.92 : ((v / 255 + 0.055) / 1.055) ** 2.4));
    for (const [name, want] of Object.entries(MIDDLE)) { const { data, info } = await sharp(join(assets, `tex/${name}_a.webp`)).removeAlpha().raw().toBuffer({ resolveWithObject: true }), n = info.width * info.height, sum = [0, 0, 0]; for (let i = 0; i < n * 3; i += 3) for (let c = 0; c < 3; c++) sum[c] += linear[data[i + c]]; sum.forEach((v, c) => expect(Math.abs(v / n / want[c] - 1), `${name} ${c}`).toBeLessThan(0.03)); }
  });
  it('are rewritten for the painter or refused, never half', () => {
    const code = `struct View { viewProj: mat4x4f, opts: vec4f }\n${GBUFFER}${GROUND}`, c = painter(code); expect(c).not.toMatch(/\bframe\.cam\b/); expect(c).toContain('let near = view.look.x;'); expect(c).not.toContain('grass * far * 0.85'); expect(() => painter(code.replace('let far = smoothstep(25.0, 130.0, dist);', 'let far = smoothstep(20.0, 130.0, dist);'))).toThrow(/rings\.ts/); expect(() => painter(code, [['not there', '']])).toThrow(/not there/);
  });
});
