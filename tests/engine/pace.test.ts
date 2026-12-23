/** The controller behind "smart upscaling: auto", fed with made-up screens and graphics cards. */
import { describe, expect, it } from 'vitest';
import { type Mode, type Pacer, createPacer, jitterSteps } from '../../src/engine/pace.ts';

/** A card that needs `full` ms for a picture with all pixels (a part of it whatever the number of pixels) on a screen of `hz`; pictures appear on refreshes only. */
interface World { hz: number; full: number | ((t: number) => number); clock?: 'card' | 'work'; fixed?: number; cpu?: number; throttle?: number; hitch?: (i: number) => number; noise?: number }
function ride(p: Pacer, w: World, seconds: number, start = 0) {
  let t = start, seed = 5, was = 1000 / w.hz; const v = 1000 / w.hz, rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647 - 0.5; }, log: { t: number; scale: number; gap: number }[] = [], changes: { t: number; to: number }[] = [];
  for (let i = 0; t < start + seconds * 1000; i++) {
    const full = typeof w.full === 'function' ? w.full(t) : w.full, share = w.fixed ?? 0.3, ms = full * (share + (1 - share) * p.scale ** 2) * (1 + (w.noise ?? 0.06) * rnd()) + (w.hitch?.(i) ?? 0), gap = Math.max(v, Math.ceil(Math.max(ms, w.cpu ?? 0) / v - 0.02) * v, w.throttle ?? 0);
    const known = w.clock === 'work' ? (i % 4 === 0 ? ms + 0.8 : 0) : i % 2 === 0 ? ms : 0;
    if (p.frame(gap + 0.3 * rnd() + (was > 40 ? -2 : 0), known, w.clock !== 'work')) changes.push({ t: (t - start) / 1000, to: p.scale }); was = gap; t += gap; log.push({ t, scale: p.scale, gap });
  }
  const tail = log.slice(-Math.floor(log.length / 3)); return { changes, fps: 1000 / (tail.reduce((a, x) => a + x.gap, 0) / tail.length), late: tail.filter(x => x.gap > tail.map(y => y.gap).sort((a, b) => a - b)[tail.length >> 1] * 1.2).length / tail.length };
}
const pacer = (least = 0.5, most = 1, mode: Mode = 'auto', smooth = 60) => { const p = createPacer(least, most); p.tune(mode, smooth); return p; };

for (const clock of ['card', 'work'] as const) describe(clock === 'card' ? 'with the clock of the card' : 'without it', { timeout: 40000 }, () => {
  it('leaves a card alone that is fast enough', () => { const p = pacer(), r = ride(p, { hz: 60, full: 9, clock }, 60); expect(r.changes).toEqual([]); expect(p.scale).toBe(1); });
  it('settles within a second and a half on a slow card, in few steps, and stays there', () => {
    for (const full of [18, 22, 27, 33]) for (const fixed of [0.15, 0.3, 0.5]) {
      const p = pacer(), r = ride(p, { hz: 60, full, clock, fixed }, 60); if (full * (fixed + (1 - fixed) * 0.25) > 14) continue;
      expect(r.changes.length, `${full} ${fixed}`).toBeLessThanOrEqual(4); expect(r.changes[0].t).toBeLessThan(1.5); expect(r.changes.filter(c => c.t > 6 && c.t < 60).length, `${full} ${fixed} ${JSON.stringify(r.changes)}`).toBeLessThanOrEqual(2); expect(r.fps).toBeGreaterThan(58);
    }
  });
  it('does not react to one hitch, nor to three in a row, nor to a hitch every few seconds', () => {
    const p = pacer(); expect(ride(p, { hz: 60, full: 10, clock, hitch: i => (i === 200 ? 180 : 0) }, 10).changes).toEqual([]);
    const a = pacer(); expect(ride(a, { hz: 60, full: 10, clock, hitch: i => (i >= 200 && i < 203 ? 60 : 0) }, 10).changes).toEqual([]);
    const b = pacer(); expect(ride(b, { hz: 60, full: 10, clock, hitch: i => (i % 150 === 149 ? 70 : 0) }, 60).changes).toEqual([]);
  });
  it('knows screens of 60, 120 and 144 pictures a second and aims at whole refreshes', () => {
    for (const [hz, smooth, want] of [[60, 60, 60], [120, 60, 60], [144, 60, 72], [120, 120, 120], [144, 120, 144], [60, 120, 60], [60, 30, 30], [144, 30, 36]]) {
      const p = pacer(0.5, 1, 'auto', smooth); p.screen(1000 / hz); const r = ride(p, { hz, full: 1000 / want * 1.35, clock }, 40); expect(r.fps, `${hz} ${smooth}`).toBeGreaterThan(want * 0.97); expect(p.scale, `${hz} ${smooth}`).toBeLessThan(1); expect(p.scale, `${hz} ${smooth}`).toBeGreaterThan(0.55);
    }
  });
  it('climbs again once there is room, but does not pump up and down', () => {
    const p = pacer(); ride(p, { hz: 60, full: 24, clock }, 20); const low = p.scale; expect(low).toBeLessThan(0.85); const r = ride(p, { hz: 60, full: 11, clock }, 40, 20000); expect(p.scale).toBeGreaterThan(0.95); expect(r.changes.length).toBeLessThanOrEqual(5);
    // a load that swings slowly around the edge
    const b = pacer(), s = ride(b, { hz: 60, full: t => 17 + 5 * Math.sin(t / 7000), clock }, 200); expect(s.changes.length).toBeLessThanOrEqual(24);
  });
  it('reports a card that is too slow at the smallest scale, and takes it back', () => { const p = pacer(), w = { hz: 60, full: 60, clock }; ride(p, w, 12); expect(p.scale).toBe(0.5); expect(p.slow).toBe(true); ride(p, { ...w, full: 20 }, 8, 12000); expect(p.slow).toBe(false); });
});

describe('other cases', { timeout: 40000 }, () => {
  it('leaves the picture alone when the browser or the processor holds the frames back', () => { for (const clock of ['card', 'work'] as const) { const a = pacer(); expect(ride(a, { hz: 60, full: 6, clock, throttle: 33.3 }, 20).changes).toEqual([]); const b = pacer(); expect(ride(b, { hz: 60, full: 6, clock, cpu: 25 }, 20).changes).toEqual([]); } });
  it('keeps fixed modes fixed, but notices when they are too much', () => { for (const [m, s] of [['native', 1], ['quality', 0.67], ['balanced', 0.58], ['performance', 0.5]] as const) { const p = pacer(0.5, 1, m); expect(p.scale).toBe(s); expect(ride(p, { hz: 60, full: 70, clock: 'card' }, 8).changes).toEqual([]); expect(p.slow).toBe(true); } });
  it('finds out about the screen by itself when the card has time to spare', () => { const p = pacer(); ride(p, { hz: 144, full: 4 }, 3); expect(1000 / p.refresh).toBeCloseTo(144, 0); ride(p, { hz: 60, full: 4 }, 5, 3000); expect(1000 / p.refresh).toBeCloseTo(60, 0); p.screen(8.4); expect(1000 / p.refresh).toBeCloseTo(120, 0); });
  it('starts afresh after the page was hidden', () => { const p = pacer(); ride(p, { hz: 60, full: 10 }, 2); expect(p.frame(25000, 200, true)).toBe(false); expect(ride(p, { hz: 60, full: 10 }, 5, 30000).changes).toEqual([]); });
  it('stays within its range and changes mode at once', () => { const p = pacer(0.58, 0.9); expect(p.scale).toBe(0.9); ride(p, { hz: 60, full: 80 }, 5); expect(p.scale).toBe(0.58); p.tune('native', 60); expect(p.scale).toBe(1); p.tune('auto', 60); expect(p.scale).toBe(0.9); p.range(0.5, 0.75); expect(p.scale).toBe(0.75); });
  it('has a jitter pattern long enough for the scale', () => { expect([1, 0.67, 0.58, 0.5].map(jitterSteps)).toEqual([16, 18, 24, 32]); });
});
