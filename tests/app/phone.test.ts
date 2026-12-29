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
  it('draws nothing more a second after somebody has paused alone, until something changes', async () => {
    const w = await party(), p = w.player('Ada'), { engine: e, model: m, game } = p; await w.run(0.5); game.actions.ride(0, 0); await w.run(5); const drawn = async (s: number) => { const was = e.pictures ?? 0; await w.run(s); return (e.pictures ?? 0) - was; };
    expect(await drawn(1)).toBeGreaterThan(55); p.input.press('pause'); await w.run(0.1); expect(m.paused).toBe(true); expect(await drawn(1)).toBeGreaterThan(30); expect(await drawn(2)).toBe(0);
    game.actions.settings({ sharpness: 0.2 }); expect(await drawn(2)).toBeGreaterThan(30); expect(await drawn(1)).toBe(0); game.hidden(); expect(await drawn(2)).toBeGreaterThan(30);
    p.input.press('pause'); await w.run(0.1); expect(m.paused).toBe(false); expect(await drawn(1)).toBeGreaterThan(55);
  });
  it('notices within a second that the phone has been turned, also when the browser does not say so', async () => {
    const w = await party(), p = w.player('Ada'), { engine: e, game } = p; await w.run(0.5); game.actions.ride(0, 0); await w.run(5); e.rims = 0; await w.run(1); expect(e.rims).toBe(0);
    vi.stubGlobal('innerWidth', 720); vi.stubGlobal('innerHeight', 1280); try { await w.run(1.1); expect(e.rims).toBe(1); expect(e.rim[0]).toBeCloseTo(0.42, 5); } finally { vi.stubGlobal('innerWidth', 1280); vi.stubGlobal('innerHeight', 720); }
  });
});
