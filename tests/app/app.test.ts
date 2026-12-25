import { beforeEach, describe, expect, it, vi } from 'vitest';
import { createCoach, type CoachView } from '../../src/app/coach.ts';
import { LOOKS, rivalLook } from '../../src/app/looks.ts';
import { openStore } from '../../src/app/store.ts';

let kept: Record<string, string> = {};
beforeEach(() => { kept = {}; vi.useFakeTimers(); vi.stubGlobal('window', globalThis); vi.stubGlobal('localStorage', { getItem: (k: string) => kept[k] ?? null, setItem: (k: string, v: string) => { kept[k] = v; } }); });

describe('rivals', () => {
  it('never wear a shirt that a player wears', () => {
    for (const mine of LOOKS) { const pack = [0, 1, 2, 3, 4].map(i => rivalLook(i, [mine.shirt])); expect(pack.map(l => l.shirt)).not.toContain(mine.shirt); expect(new Set(pack.map(l => l.shirt)).size).toBe(5); }
    expect(rivalLook(2, LOOKS.map(l => l.shirt))).toBeDefined();
  });
});

describe('what is remembered', () => {
  it('starts with a name, an outfit and sensible settings', () => { const { data } = openStore(); expect(data.name.length).toBeGreaterThan(1); expect(LOOKS).toContainEqual(data.look); expect(data.settings.master).toBeGreaterThan(0); expect(data.best.timeMs).toBeNull(); });
  it('comes back as it was', () => { const a = openStore(); a.data.name = 'Mira'; a.data.settings.units = 'kmh'; a.data.best.timeMs = 201234; a.save(); vi.runAllTimers(); const b = openStore().data; expect([b.name, b.settings.units, b.best.timeMs]).toEqual(['Mira', 'kmh', 201234]); });
  it('keeps the lightest picture once a phone needed it', () => { const a = openStore(); a.data.settings.quality = 'least'; Object.assign(a.data, { light: true, step: 0 }); a.save(); vi.runAllTimers(); const b = openStore().data; expect([b.settings.quality, b.light, b.step]).toEqual(['least', true, 0]); });
  it('keeps the better time when two tabs are open', () => { const a = openStore(), b = openStore(); a.data.best.timeMs = 199000; a.save(); vi.runAllTimers(); b.data.settings.master = 0.3; b.save(); vi.runAllTimers(); expect(openStore().data.best.timeMs).toBe(199000); });
  it('never takes back what another tab has won or learned', () => {
    const a = openStore(), b = openStore(); b.data.unlocks = { rockets: true, aliens: true }; b.data.learned.slide = 3; b.data.rides = 12; b.save(); vi.runAllTimers(); a.data.settings.master = 0.2; a.data.learned.steer = 2; a.save(); vi.runAllTimers();
    const c = openStore().data; expect(c.unlocks).toEqual({ rockets: true, aliens: true }); expect(c.learned).toMatchObject({ slide: 3, steer: 2 }); expect(c.rides).toBe(12); expect(c.settings.master).toBe(0.2); expect(a.data.unlocks).toEqual({ rockets: true, aliens: true });
  });
  it('knows in which browser WebGPU has failed', () => { expect(openStore().data.webgl).toBe(''); const a = openStore(); a.data.webgl = 'Chrome/131 on a phone'; a.save(); vi.runAllTimers(); expect(openStore().data.webgl).toBe('Chrome/131 on a phone'); kept['duskline.1'] = JSON.stringify({ webgl: 7 }); expect(openStore().data.webgl).toBe(''); });
  it('survives nonsense', () => {
    for (const bad of ['{', 'null', '[]', '7', JSON.stringify({ name: 4, look: { shirt: -1, body: 9, board: 77 }, settings: { quality: 'max', fov: 1e9, master: 'loud', units: 'knots' }, best: { timeMs: 5 }, learned: { slide: 'x' } })]) {
      kept['duskline.1'] = bad; const { data } = openStore(); expect(typeof data.name).toBe('string'); expect(data.settings.quality).toBe('auto'); expect(data.settings.fov).toBeLessThanOrEqual(90); expect(['mph', 'kmh']).toContain(data.settings.units); expect(data.best.timeMs).toBeNull(); expect(data.look.who).toBeLessThanOrEqual(1); expect(data.look.board).toBeLessThanOrEqual(3); expect(data.learned.slide).toBeUndefined();
    }
  });
  it('works where storage is closed', () => { vi.stubGlobal('localStorage', { getItem() { throw new Error('closed'); }, setItem() { throw new Error('closed'); } }); const s = openStore(); s.save(); expect(() => vi.runAllTimers()).not.toThrow(); });
});

describe('the coach', () => {
  const view = (o: Partial<CoachView> = {}): CoachView => ({ clock: 4000, speed: 14, controls: { steer: 0, tuck: false, brake: false, slide: false }, worst: 0, bend: 0, lying: false, done: false, device: 'keys', ...o });
  const run = (c: ReturnType<typeof createCoach>, seconds: number, v: CoachView) => { let t = ''; for (let i = 0; i < seconds * 20; i++) t = c.update(0.05, v); return t; };
  it('asks for a slide the moment a bend comes too fast, whatever it was saying', () => { const c = createCoach({}, () => {}); expect(run(c, 0.5, view())).toMatch(/steer/i); expect(run(c, 0.1, view({ worst: 0.9 }))).toMatch(/space/); });
  it('names the control of the device in hand', () => { const c = createCoach({ steer: 9, tuck: 9 }, () => {}); expect(run(c, 0.1, view({ worst: 0.9, device: 'touch' }))).not.toMatch(/space/); });
  it('stops explaining what the rider can do', () => {
    const learned: Record<string, number> = {}, save = vi.fn(), c = createCoach(learned, save); for (let k = 0; k < 4; k++) { run(c, 0.6, view({ controls: { steer: 0, tuck: false, brake: false, slide: true } })); run(c, 0.1, view()); }
    expect(learned.slide).toBeGreaterThanOrEqual(3); expect(save).toHaveBeenCalled(); expect(run(c, 0.2, view({ worst: 0.9 }))).not.toMatch(/Hold space/);
  });
  it('a hint of the fight steps back after five seconds and leaves room for the lessons, but a bolt and a locked target cannot wait', () => {
    const fight = { energy: 1, ammo: 0, locked: false, crate: false, beside: false, bolt: false, fuel: -1 }, c = createCoach({ steer: 9, slide: 9, tap: 9 }, () => {}); let skill = 0, tuck = 0; for (let t = 0; t < 40; t += 0.05) { const line = c.update(0.05, view({ clock: 4000 + t * 1000, fight: { ...fight } })); if (/ring is full/.test(line)) skill += 0.05; if (/tuck/.test(line)) tuck += 0.05; }
    expect(skill).toBeGreaterThan(8); expect(skill).toBeLessThan(18); expect(tuck).toBeGreaterThan(3); const d = createCoach({}, () => {}); run(d, 7, view({ fight: { ...fight, bolt: true } })); expect(run(d, 0.2, view({ fight: { ...fight, bolt: true } }))).toMatch(/Plasma/);
  });
  it('a rider who burns the jets in short bursts has learned them too', () => {
    const learned: Record<string, number> = {}, c = createCoach(learned, () => {}), fight = { energy: 0, ammo: 0, locked: false, crate: false, beside: false, bolt: false }; let fuel = 1; for (let i = 0; i < 2000; i++) { const burn = i % 100 < 30; fuel = Math.min(1, Math.max(0.3, fuel + (burn ? -0.015 : 0.02))); c.update(0.05, view({ clock: 9000 + i * 50, fight: { ...fight, fuel } })); } expect(learned.jets).toBeGreaterThanOrEqual(3);
  });
  it('is quiet while somebody lies on the road or has finished', () => { const c = createCoach({}, () => {}); expect(run(c, 1, view({ lying: true, worst: 1 }))).toBe(''); expect(run(c, 1, view({ done: true, worst: 1 }))).toBe(''); });
});
it('gives rivals outfits of their own', () => { expect(new Set([0, 1, 2, 3, 4, 5, 6].map(i => rivalLook(i).shirt)).size).toBe(7); expect(rivalLook(0)).not.toEqual(LOOKS[0]); });
