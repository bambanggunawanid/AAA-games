import { describe, expect, it } from 'vitest';
import { SOUND_SPEED, allocator, approach, doppler, fade, hear, type Heard } from '../../src/audio/space.ts';

const still = { vx: 0, vy: 0, vz: 0 }, at = (x: number, y: number, z: number, vx = 0, vy = 0, vz = 0) => ({ x, y, z, vx, vy, vz });
const ears = (o: Partial<ReturnType<typeof at> & { fx: number; fy: number; fz: number }> = {}) => ({ ...at(0, 0, 0), fx: 0, fy: 0, fz: 1, ...o });
const out = (): Heard => ({ dist: 0, pan: 0, back: 0, ratio: 1, closing: 0 });

describe('Doppler', () => {
  it('leaves the pitch alone when nothing moves', () => expect(doppler(0, 0, 1, still, still)).toBe(1));

  it('follows (c + listener) / (c - source) head on', () => {
    // listener 20 m/s towards +z, car 15 m/s towards -z, still ahead of the listener
    expect(doppler(0, 0, 1, { vx: 0, vy: 0, vz: 20 }, { vx: 0, vy: 0, vz: -15 })).toBeCloseTo((SOUND_SPEED + 20) / (SOUND_SPEED - 15), 10);
    // the same car once it is behind
    expect(doppler(0, 0, -1, { vx: 0, vy: 0, vz: 20 }, { vx: 0, vy: 0, vz: -15 })).toBeCloseTo((SOUND_SPEED - 20) / (SOUND_SPEED + 15), 10);
  });

  it('is silent about movement across the line of sight', () => expect(doppler(1, 0, 0, { vx: 0, vy: 0, vz: 30 }, { vx: 0, vy: 0, vz: -30 })).toBe(1));

  it('keeps the pitch of a rider who goes at the same speed', () => expect(doppler(0, 0, 1, { vx: 0, vy: 0, vz: 25 }, { vx: 0, vy: 0, vz: 25 })).toBeCloseTo(1, 12));

  it('drops by a good fourth when an oncoming car passes, and only ever falls', () => {
    const l = ears({ vz: 22 }), h = out();
    let last = Infinity, first = 0;
    for (let t = -3; t <= 3; t += 0.02) {
      const r = hear({ ...l, z: 22 * t }, at(3, 0, -16 * t, 0, 0, -16), h).ratio;
      if (last === Infinity) first = r; else expect(r).toBeLessThanOrEqual(last + 1e-12);
      last = r;
    }
    expect(12 * Math.log2(first / last)).toBeGreaterThan(3.5); expect(12 * Math.log2(first / last)).toBeLessThan(5);
  });

  it('stays finite for nonsense speeds', () => { for (const v of [343, 400, 1e6, -1e6]) { const r = doppler(0, 0, 1, still, { vx: 0, vy: 0, vz: v }); expect(r).toBeGreaterThanOrEqual(0.5); expect(r).toBeLessThanOrEqual(2); } });
});

describe('direction', () => {
  // The world is x east, y up, z south to north on this road; forward x up is the right hand.
  it('puts forward x up on the right', () => {
    const h = out();
    expect(hear(ears({ fx: 0, fz: 1 }), at(-5, 0, 0), h).pan).toBeCloseTo(1);
    expect(hear(ears({ fx: 0, fz: 1 }), at(5, 0, 0), h).pan).toBeCloseTo(-1);
    expect(hear(ears({ fx: 1, fz: 0 }), at(0, 0, 5), h).pan).toBeCloseTo(1);
    expect(hear(ears({ fx: 0, fz: -1 }), at(5, 0, 0), h).pan).toBeCloseTo(1);
  });
  it('knows front from back and measures the closing speed', () => {
    const h = hear(ears({ vz: 10 }), at(0, 0, 40, 0, 0, -5), out());
    expect(h.pan).toBeCloseTo(0); expect(h.back).toBe(0); expect(h.closing).toBeCloseTo(15); expect(h.dist).toBeCloseTo(40);
    expect(hear(ears(), at(0, 0, -8), out()).back).toBeCloseTo(1);
  });
  it('survives a source inside the head', () => { const h = hear(ears(), at(0, 0, 0, 3, 0, 0), out()); for (const v of Object.values(h)) expect(Number.isFinite(v)).toBe(true); });
});

describe('distance', () => {
  it('is full near by, falls steadily and ends in silence', () => {
    expect(fade(1, 3, 200)).toBe(1); expect(fade(200, 3, 200)).toBe(0); expect(fade(500, 3, 200)).toBe(0);
    let last = 1; for (let d = 3; d < 210; d += 1) { const g = fade(d, 3, 200); expect(g).toBeLessThanOrEqual(last); last = g; }
    expect(20 * Math.log10(fade(24, 3, 200) / fade(12, 3, 200))).toBeCloseTo(-5.54, 1);
  });
});

describe('closest approach', () => {
  it('tells when and how close', () => {
    const a = approach(ears({ vz: 20 }), at(2.5, 0, 70, 0, 0, -15), { time: 0, gap: 0, speed: 0 });
    expect(a.time).toBeCloseTo(2); expect(a.gap).toBeCloseTo(2.5); expect(a.speed).toBeCloseTo(35);
    expect(approach(ears({ vz: 20 }), at(2.5, 0, -35, 0, 0, -15), { time: 0, gap: 0, speed: 0 }).time).toBeCloseTo(-1);
    expect(approach(ears(), at(3, 0, 4), { time: 0, gap: 0, speed: 0 })).toEqual({ time: 0, gap: 5, speed: 0 });
  });
});

describe('voices', () => {
  const s = (id: string, z: number) => ({ id, x: 0, y: 0, z }), ids = (list: { id: string }[], slot: Int32Array) => Array.from(slot, i => (i < 0 ? '-' : list[i].id)).join('');
  it('gives the nearest a voice and leaves far ones out', () => {
    const pick = allocator(2, 50), list = [s('a', 30), s('b', 10), s('c', 20), s('d', 90)];
    expect(ids(list, pick(list, ears(), 0.016)).split('').sort().join('')).toBe('bc');
  });
  it('keeps a voice with its source while the order changes', () => {
    const pick = allocator(3, 100);
    let list = [s('a', 10), s('b', 20), s('c', 30)];
    const first = ids(list, pick(list, ears(), 0.016));
    list = [s('c', 5), s('b', 21), s('a', 22)];
    for (let i = 0; i < 10; i++) expect(ids(list, pick(list, ears(), 0.016))).toBe(first);
  });
  it('lets a voice rest before it is handed on', () => {
    const pick = allocator(1, 100, 0.2), a = [s('a', 10)], b = [s('b', 5)];
    pick(a, ears(), 0.016);
    expect(pick(b, ears(), 0.016)[0]).toBe(-1);
    for (let i = 0; i < 14; i++) pick(b, ears(), 0.016);
    expect(pick(b, ears(), 0.016)[0]).toBe(0);
  });
  it('never gives one source two voices, whatever comes and goes', () => {
    const pick = allocator(4, 60); let r = 1; const rnd = () => (r = (r * 16807) % 2147483647) / 2147483647;
    for (let n = 0; n < 500; n++) {
      const list = Array.from({ length: Math.floor(rnd() * 9) }, (_, i) => s('abcdefghi'[i], rnd() * 90)), used = Array.from(pick(list, ears(), 0.05)).filter(i => i >= 0);
      expect(new Set(used).size).toBe(used.length); for (const i of used) expect(list[i].z).toBeLessThanOrEqual(60);
    }
  });
});
