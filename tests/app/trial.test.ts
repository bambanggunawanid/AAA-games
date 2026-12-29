/** The speed test inside of the game (party.ts), with a made-up card: it begins and ends without leaving a trace, always rides the same road, and what it finds is kept. */
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from 'vitest';
const card = vi.hoisted(() => ({ ms: 21, freed: 0, clock: false }));
vi.mock('../../src/app/card.ts', () => ({ createCard: () => { let free = 0; return { clock: card.clock, free() { card.freed++; }, time(chew: number, draw: (next: () => void) => void, done: (w: object) => void) { const from = performance.now(); let n = 0; draw(() => { n++; }); free = Math.max(free, from) + chew * 0.3 + n * card.ms; setTimeout(() => done({ told: n * 2, total: free - from + 1, card: null }), free - from + 1); } }; } }));
import { COURSE, PLAN, SECONDS } from '../../src/app/bench.ts';
import { STEPS } from '../../src/engine/quality.ts';
import { createHazards } from '../../src/game/obstacles.ts';
import { createSession } from '../../src/game/session.ts';
import { real, realGround, realThings } from '../game/world.ts';
import { type Player, globals, page, party } from './party.ts';

beforeAll(() => { globals(); vi.stubGlobal('screen', { width: 915, height: 412 }); vi.stubGlobal('devicePixelRatio', 2.625); vi.stubGlobal('innerWidth', 915); vi.stubGlobal('innerHeight', 412); vi.stubGlobal('navigator', { userAgent: 'Mozilla/5.0 (Linux; Android 14; SM-A155F Build/UP1A.231005.007; wv) AppleWebKit/537.36 (KHTML, like Gecko) Version/4.0 Chrome/131.0.6778.135 Mobile Safari/537.36', hardwareConcurrency: 8, deviceMemory: 4 }); });
afterAll(() => { vi.useRealTimers(); }); afterEach(() => { page.hidden = false; });

/** Somebody who sits in the settings, with an engine that writes down how it is told to draw. */
async function sitter(name = 'Wilhelmina') {
  const w = await party(), p = w.player(name), e = p.engine, told: { at: number; out: string[]; scale: number; s: number; d: number; cars: number }[] = []; let how: { step: number; scale: number } | null = null; const fixed: unknown[] = [];
  Object.assign(e, { without: null, scale: 0.61, drawn: [1600, 720], begin(x: object) { fixed.push(x); }, g: { adapter: 'Mali-G57 MC2', device: { features: new Set(['timestamp-query']) } }, fix(x: typeof how) { how = x; fixed.push(x && { step: x.step, scale: x.scale }); if (x) Object.assign(e, { step: x.step, scale: x.scale }); } });
  const render = e.render = (f: object) => { e.last = f; const r = p.game.state.ride?.rider; if (e.without) told.push({ at: performance.now(), out: [...e.without], scale: how?.scale ?? 0, s: r?.s ?? 0, d: r?.d ?? 0, cars: p.stage.cast?.cars.length ?? 0 }); }, { draw } = p.stage; p.game.actions.open('settings'); await w.run(0.2); told.length = 0; fixed.length = 0;
  return { w, p, told, fixed, clean: () => e.render === render && p.stage.draw === draw && e.without === null, through: () => w.run(60, () => !!p.model.speed?.done) };
}
const start = (p: Player) => { p.game.actions.speedTest(true); };

describe('the piece of road', () => {
  it.skipIf(!real)('is straight, with a rival and a car ahead, and nothing happens on it', () => {
    const s = createSession(real!, realGround!, createHazards(realThings), { seed: COURSE.seed, bots: 3, traffic: 1, gridIndex: 0, assist: 0.35, solo: true, skills: true }), idle = { steer: 0, tuck: false, brake: false, slide: false }, seen: string[] = []; s.update(COURSE.clock, idle, []); s.put(COURSE.s, COURSE.d, COURSE.v);
    for (let ms = 0; ms <= 2300; ms += 1000 / 60) { for (const e of s.update(COURSE.clock + ms, idle, [])) seen.push(e.type); const r = s.rider, ahead = Math.min(...s.bots.map(b => b.state.s - r.s).filter(x => x > 0)); expect(ahead, `${ms}`).toBeGreaterThan(6); expect(ahead).toBeLessThan(30); expect(Math.abs(r.d - COURSE.d)).toBeLessThan(1); expect(r.speed).toBeGreaterThan(14); if (ms < 1700) expect(s.cars.some(c => c.s - r.s > 8 && c.s - r.s < 100), `car at ${ms}`).toBe(true); }
    expect(seen.filter(e => e !== 'section' && e !== 'ready')).toEqual([]);
  });
});

describe('the speed test in the game', { timeout: 60000 }, () => {
  it('goes through all stages in half a minute, tells what it has found, and leaves everything as it was', async () => {
    const { p, told, fixed, clean, w } = await sitter(), rides = p.saved.rides, steps = STEPS.length; p.model.mode = 1; p.model.time = 1; start(p); expect(p.model.screen).toBe('ride'); expect(clean()).toBe(false); const says: string[] = [], bare: string[] = [];
    const seconds = await w.run(60, () => { const s = p.model.speed!; if (s.says && says.at(-1) !== s.says) says.push(s.says); if (s.bare) bare.push(s.says); expect(p.model.hud.hint).toBe(''); return !!s.done; }); expect(seconds).toBeGreaterThan(20); expect(seconds).toBeLessThan(SECONDS + 6); await w.run(0.1);
    expect(says).toEqual(PLAN.map(s => s.says)); expect(new Set(bare)).toEqual(new Set(['No words, no numbers'])); expect(new Set(told.map(t => t.out.join()))).toEqual(new Set(PLAN.map(s => [...s.out].join()))); expect(new Set(told.map(t => t.scale.toFixed(3)))).toEqual(new Set(['1.000', '0.707']));
    expect(clean()).toBe(true); expect(card.freed).toBe(1); expect(fixed.at(-2)).toBeNull(); expect(p.model.screen).toBe('speed'); expect(p.game.state.ride).toBeNull(); expect([p.model.mode, p.model.time, p.saved.rides]).toEqual([1, 1, rides]);
    const { title, lines, text } = p.model.speed!.done!; expect(title).toMatch(/^\d+ pictures a second$/); expect(lines.length).toBe(2); for (const x of ['Mali-G57 MC2', 'Android 14, web view 131.0.6778.135, 8 cores, 4 GB', 'Screen 2402 x 1082', 'WebGPU with clock']) expect(text).toContain(x); expect(text).not.toMatch(/Wilhelmina|SM-|https?:|ride\.example/); expect(Number(/^everything ([\d.]+)/m.exec(text)![1])).toBeCloseTo(21, 0);
    expect(text).toMatch(/It was detail 2, 61 %$/);
    // what was found: handed over, saved, and the way back leads to the title
    const last = fixed.at(-1) as { fps: number; pixels: number; step: number }; expect(last.step).toBeLessThan(steps); expect(last.fps).toBeGreaterThanOrEqual(30); expect(last.pixels).toBeGreaterThan(0.2); expect([p.saved.step, p.saved.pace.gpu]).toEqual([last.step, last]); p.game.actions.speedTest(false); expect(p.model.screen).toBe('title'); expect(p.model.speed).toBeNull();
  });
  it.skipIf(!real)('rides the same few metres in every stage, by day', async () => {
    const { p, told, through } = await sitter(); p.model.time = 1; start(p); expect(p.engine.night).toBe(false); await through(); const by = new Map<string, number[]>(); for (const t of told) { const k = `${t.out.join()} ${t.scale}`; by.set(k, [...by.get(k) ?? [], t.s]); expect(t.s).toBeGreaterThanOrEqual(COURSE.s - 0.01); expect(t.s).toBeLessThan(COURSE.s + 45); expect(Math.abs(t.d - COURSE.d)).toBeLessThan(1); expect(t.cars).toBeGreaterThan(0); }
    expect(by.size).toBe(PLAN.length - 2); for (const [k, s] of by) { expect(Math.min(...s), k).toBeLessThan(COURSE.s + 1); expect(Math.max(...s), k).toBeGreaterThan(COURSE.s + 20); }          // the first, the last and the one without words look the same to the card
  });
  it('can be left at any time, with the back key or because the page is hidden, and then nothing is kept', async () => {
    for (const how of ['pause', 'button', 'hidden'] as const) {
      const { p, w, clean, fixed } = await sitter(), was = { step: p.saved.step, pace: { ...p.saved.pace }, smooth: p.saved.settings.smooth }; start(p); await w.run(how === 'button' ? 0.05 : 9); expect(p.model.speed!.at).toBeGreaterThan(how === 'button' ? -1 : 0.3); if (how === 'pause') { p.input.press('pause'); await w.run(0.1); } else if (how === 'button') p.game.actions.speedTest(false); else p.game.hidden();
      expect(clean(), how).toBe(true); expect(fixed.slice(-2)).toEqual([{ step: 1, scale: 0.61 }, null]); expect(p.model.screen).toBe('settings'); expect(p.model.speed).toBeNull(); expect(p.game.state.ride).toBeNull(); expect({ step: p.saved.step, pace: { ...p.saved.pace }, smooth: p.saved.settings.smooth }).toEqual(was); await w.run(1); expect(p.model.screen).toBe('settings');
      start(p); await w.run(1); expect(p.model.screen).toBe('ride'); p.game.actions.speedTest(false);           // and it can begin again
    }
  });
  it('waits until the rest of the land is there, and says so', async () => {
    const { p, w } = await sitter(); let come = () => {}; p.engine.enrich = () => new Promise<void>(ok => { come = ok; }); start(p); await w.run(5); expect(p.model.speed).toMatchObject({ at: 0, says: 'Fetching the land' }); come(); await w.run(2); expect(p.model.speed!.says).toBe(PLAN[0].says); expect(p.model.speed!.at).toBeGreaterThan(0.05); p.game.actions.speedTest(false);
    p.engine.enrich = () => Promise.reject(new Error('no network')); start(p); await w.run(2); expect(p.model.speed!.says).toBe(PLAN[0].says); p.game.actions.speedTest(false);          // what does not come is not waited for
  });
  it('does not take the road from a ride that is going on', async () => { const { p, w } = await sitter(); p.game.actions.ride(0, 0); await w.run(1); const s = p.game.state.ride; start(p); expect(p.game.state.ride).toBe(s); expect(p.model.speed ?? null).toBeNull(); });
  it('says that an even 30 is best on a phone that cannot do more with a good picture, and leaves the wish of the player alone', async () => { for (const [ms, was] of [[30, 60], [21, 60], [6, 120], [6, 60], [6, 30]] as const) { card.ms = ms; const { p, through } = await sitter(); p.saved.settings.smooth = was; start(p); await through(); expect(p.saved.settings.smooth, `${ms} ${was}`).toBe(was); }
    card.ms = 30; const { p, through } = await sitter(); start(p); await through(); card.ms = 21; expect(p.model.speed!.done!.lines[1]).toMatch(/even 30\.$/); });
});
