/** The light way with its pace, on a context that only writes down what it is told: other numbers of pixels and other steps while somebody rides. */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { STEPS } from '../../src/engine/quality.ts';
import { type Bench, bench, canServe } from './webgl.ts';

describe.skipIf(!canServe)('a phone that is too slow', () => {
  let b: Bench, t = 0, s = 300; beforeAll(async () => { b = await bench(['rider_a', 'rider_b', 'rider_anim', 'board', 'wagon', 'van', 'pickup', 'oak_a', 'grass'], undefined, 1); b.engine.resize(2402, 1081); }, 60000); afterAll(() => b?.engine.destroy());
  /** Refreshes of a screen with 60 of them a second, of which every picture needs so many ms. */
  const ride = (seconds: number, ms: () => number, cut = false) => { let free = t; for (const end = t + seconds * 1000; t < end; t += 1000 / 60) if (t >= free && b.engine.due(t)) { free = t + ms(); b.engine.resize(2402, 1081); b.frame(s += 0.2, cut); cut = false; } };
  const calls = (name: string) => b.fake.log.filter(([k]) => k === name).map(([, a]) => a as number[]), drawn = () => { const c = calls('blitFramebuffer').at(-1); if (c) part = [c[2], c[3]]; return part; }; let part = [0, 0];

  it('gets fewer pixels and a lower rate, and nothing is made anew for that', () => {
    ride(0.5, () => 5, true); expect(b.engine.found).toBeNull(); b.fake.loud = true; ride(0.1, () => 5); const [w0, h0] = drawn(); b.fake.reset(); let last = ''; const sizes = new Set<string>(); for (let i = 0; i < 20; i++) { ride(0.2, () => 14 + 26 * (drawn()[0] * drawn()[1]) / (w0 * h0)); last = drawn().join('x'); sizes.add(last); }
    expect(sizes.size).toBeGreaterThan(1); const [w, h] = drawn(); expect(w * h).toBeLessThan(w0 * h0); expect(w / h).toBeCloseTo(2402 / 1081, 1); for (const k of ['texStorage2D', 'renderbufferStorageMultisample', 'createProgram', 'createFramebuffer']) expect(calls(k), k).toEqual([]);
    // exactly this part is cleared, drawn and put together
    expect(calls('scissor').at(-1)).toEqual([0, 0, w, h]); expect(calls('viewport')).toContainEqual([0, 0, w, h]); expect(calls('blitFramebuffer').at(-1)!.slice(0, 8)).toEqual([0, 0, w, h, 0, 0, w, h]); const on = b.fake.log.filter(([k, a]) => (k === 'enable' || k === 'disable') && a[0] === b.fake.gl.SCISSOR_TEST).map(([k]) => k); expect(on.length % 2).toBe(0); expect(on.at(-1)).toBe('disable');
    b.fake.loud = false; b.fake.log.length = 0;
  });
  it('gets a poorer land at once when it cannot go on like that, but no other grass before the next cut', () => {
    const { grass } = b.engine.quality; expect(b.engine.step).toBe(1); ride(12, () => 90); expect(b.engine.step).toBe(0); expect(b.engine.quality.lod).toBe(STEPS[0].lod); expect(b.engine.quality.grass).toBe(grass); b.frame(s, true); expect(b.engine.quality.grass).toBe(STEPS[0].grass);
  });
  it('draws a ride that is paused only now and then, and at once when it goes on', () => {
    b.fake.reset(); let n = 0; const one = (dt: number) => { t += 34; if (!b.engine.due(t)) return; n++; b.frame(s, false, dt); }; one(0.016); for (let i = 0; i < 40; i++) one(0); const count = b.fake.calls.get('blitFramebuffer')!; expect(n).toBeGreaterThan(35); expect(count).toBeLessThan(9); one(0.016); expect(b.fake.calls.get('blitFramebuffer')).toBe(count + 1);
  });
});
