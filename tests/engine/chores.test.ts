/** Work beside the running game: how much of a picture it may take, and that it goes on when nobody draws. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { createChores } from '../../src/engine/chores.ts';

describe('chores', () => {
  let now = 0; beforeEach(() => { now = 0; vi.useFakeTimers(); }); afterEach(() => { vi.useRealTimers(); });
  const all = async () => { for (let i = 0; i < 50; i++) await Promise.resolve(); };
  /** Somebody with `ms` of work in pieces of `piece`. */
  const worker = (c: ReturnType<typeof createChores>, ms: number, piece: number, done: { ms: number }) => (async () => { while (done.ms < ms) { await c.turn(); do { now += piece; done.ms += piece; } while (done.ms < ms && !c.over); } })();

  it('take no more of a picture than they are given, and say how much that was', async () => {
    const c = createChores(() => now), done = { ms: 0 }; c.gentle = true; void worker(c, 100, 0.25, done); await all(); expect(done.ms).toBe(0); let last = 0; c.picture(2);
    for (let i = 0; i < 20; i++) { await all(); const spent = done.ms - last; last = done.ms; expect(spent).toBeGreaterThanOrEqual(2); expect(spent).toBeLessThanOrEqual(2.25); now += 14; expect(c.picture(2)).toBeCloseTo(spent, 5); }
    // what the game takes itself comes out of the same two milliseconds
    await all(); last = done.ms; now += 14; expect(c.share(2)).toBe(1); c.picture(2); await all(); expect(done.ms - last).toBeLessThanOrEqual(1.25); expect(done.ms).toBeGreaterThan(last);
    await all(); last = done.ms; now += 14; c.picture(0); await all(); expect(done.ms).toBe(last);                                    // nothing to spare in this picture
  });
  it('give a long piece a picture of its own, and everybody a turn', async () => {
    const c = createChores(() => now), log: string[] = []; c.gentle = true; void (async () => { for (let i = 0; i < 3; i++) { await c.whole(); now += 5; log.push(`a${i}`); } })(); void (async () => { for (let i = 0; i < 3; i++) { await c.whole(); now += 5; log.push(`b${i}`); } })();
    for (let i = 1; i <= 6; i++) { now += 10; c.picture(2); await all(); expect(log.length).toBe(i); } expect(log).toEqual(['a0', 'b0', 'a1', 'b1', 'a2', 'b2']);
  });
  it('do not wait for pictures while the page loads or is hidden', async () => {
    const c = createChores(() => now), done = { ms: 0 }; void worker(c, 100, 1, done); await all(); expect(done.ms).toBe(100);         // loading: nobody is gentle yet
    c.gentle = true; const later = { ms: 0 }; c.picture(2); void worker(c, 100, 1, later); await all(); expect(later.ms).toBeLessThan(5); for (let i = 0; i < 30 && later.ms < 100; i++) { now += 250; await vi.advanceTimersByTimeAsync(250); } expect(later.ms).toBe(100);
  });
});
