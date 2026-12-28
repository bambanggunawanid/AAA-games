/** What a ride on a phone asks of the parts around it. */
import { afterAll, beforeAll, describe, expect, it, vi } from 'vitest';
import { globals, party } from './party.ts';
beforeAll(globals); afterAll(() => { vi.useRealTimers(); });

describe('a ride on a phone', () => {
  it('tells the sound at most forty times a second what happens, and hands the dark edges to the picture only while they change', async () => {
    const w = await party(), p = w.player('Ada'), { engine: e, model: m, game } = p; await w.run(0.5); expect(m.drawn).toBe(true); expect(e.rim?.[2] ?? 0).toBe(0);          // the menus have shades of their own
    game.actions.ride(0, 0); await w.run(6); e.told = e.rims = 0; await w.run(3); expect(e.told).toBeGreaterThan(60); expect(e.told).toBeLessThanOrEqual(120); expect(e.rims).toBe(0); expect(e.rim[2]).toBe(1);
    game.actions.quit(); await w.run(1); expect(e.rims).toBeGreaterThan(5); expect(e.rims).toBeLessThan(25); expect(e.rim[2]).toBe(0);
  });
});
