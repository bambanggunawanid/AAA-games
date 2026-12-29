/** The pace of the light way, on made-up phones: slow cards, slow processors, screens of 60, 90 and 120, a summer day. */
import { describe, expect, it } from 'vitest';
import { type Found, type Rhythm, createRhythm } from '../../src/engine/rhythm.ts';

/** What a picture costs, in ms: `page` JavaScript, `driver` the browser's own work for the card, `fixed` + `pixel` for each million of them on the card. `load`: more in the forest; `heat`: everything
 *  slower. `clock`: the card tells its time, or one only hears when it is done, a few ms late. `lazy`: the card's clock goes down when there is little to do, as it does on every phone.
 *  `busy`: ms that somebody else keeps the card busy for each picture. `then`: from this second on the screen has so many refreshes.
 *  `held`: the browser calls at every second refresh only, whatever there is to do. `dearer`: how much more a richer land costs. */
interface Phone { hz: number; page: number; driver: number; fixed: number; pixel: number; clock?: 'card' | 'done'; lazy?: boolean; held?: boolean; dearer?: number; noise?: number; load?: (s: number) => number; heat?: (s: number) => number; hitch?: (i: number, s: number) => number; busy?: (s: number) => number; then?: readonly [number, number] }
/** Rides for some seconds with cuts in the dark at the given ones. The browser waits for the page and never lets more than two pictures be on their way. */
function ride(r: Rhythm, f: Phone, seconds: number, cuts: readonly number[] = [0], from = 0) {
  let v = 1000 / f.hz, t = 0; const base = r.step; let seed = 5, page = 0, driver = 0, card = 0, pace = 1, worked = 0, seen = 0, was = '', last = -1, i = 0; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }, about = () => 1 + (f.noise ?? 0.08) * (rnd() + rnd() - 1) * 2;
  const way: number[] = [], news: { at: number; ms: number }[] = [], due = cuts.slice(), drawn: { s: number; gap: number; late: boolean; share: number }[] = [], changes: { s: number; fps: number; pixels: number; step: number }[] = [];
  for (let k = 0; t < seconds * 1000; k++, t += v) {
    const s = t / 1000; if (f.then && s > f.then[0]) v = 1000 / f.then[1]; if ((f.held && k % 2) || t < page) continue; while (way.length && way[0] <= t) way.shift(); if (way.length > 1) continue;
    if (due.length && s >= due[0]) { due.shift(); r.cut(true); } if (!r.due(from + t + (rnd() - 0.5) * 0.05)) continue;
    const slow = f.heat?.(s) ?? 1, much = (f.load?.(s) ?? 1) * (f.dearer ?? 1.3) ** (r.step - base), js = f.page * about() * slow + (f.hitch?.(i, s) ?? 0), B = r.every * r.refresh;
    if (f.lazy && t - seen > 60) { const u = worked / (t - seen); pace = u > 0.9 ? Math.min(1, pace * 1.35) : u < 0.7 ? Math.max(0.35, pace * 0.88) : pace; worked = 0; seen = t; }
    page = t + js; driver = Math.max(driver, page - js * 0.3) + f.driver * about() * slow * much; const ms = (f.fixed + f.pixel * r.pixels) * about() * slow * much / pace + (f.busy?.(s) ?? 0); card = Math.max(card, driver - f.driver * 0.5) + ms; worked += ms; way.push(card);
    if (last >= 0) drawn.push({ s, gap: t - last, late: t - last > B + v * 0.5, share: (f.fixed + f.pixel * r.pixels) * slow * much / B }); last = t;
    if (f.clock !== 'done') news.push({ at: card + 4, ms }); else if (i % 4 === 0) news.push({ at: card + 4, ms: card - page + 1 + rnd() * 4 }); let got = 0; while (news.length && news[0].at <= page) got = news.shift()!.ms; r.drew(js, got, f.clock !== 'done'); i++;
    const now = `${r.every} ${r.pixels.toFixed(3)} ${r.step}`; if (now !== was) { was = now; changes.push({ s, fps: Math.round(1000 / (r.every * r.refresh)), pixels: r.pixels, step: r.step }); }
  }
  const dark = (s: number) => cuts.some(c => s > c - 0.1 && s < c + 1), light = drawn.filter(x => x.s > 2 && !dark(x.s)), at = (s: number) => changes.filter(c => c.s <= s).at(-1)!, end = changes.at(-1)!;
  return { at, end, late: light.filter(x => x.late).length / light.length, share: light.slice(-600).reduce((a, x) => a + x.share, 0) / Math.min(600, light.length), later: changes.filter(c => c.s > 2 && !dark(c.s)), changes };
}
const PHONES = {
  fast: { hz: 60, page: 3, driver: 3, fixed: 1.5, pixel: 3 }, medium: { hz: 60, page: 5, driver: 5, fixed: 4, pixel: 10 }, slow: { hz: 60, page: 6, driver: 6, fixed: 6, pixel: 18 }, slower: { hz: 60, page: 8, driver: 9, fixed: 9, pixel: 32 },
} satisfies Record<string, Phone>;
const fresh = (hz: number, start: Found | null = null) => { const r = createRhythm(start); r.screen(1000 / hz); return r; };

for (const clock of ['card', 'done'] as const) for (const lazy of [false, true]) describe(`${clock === 'card' ? 'the card tells its time' : 'one hears when the card is done'}${lazy ? ', and saves power' : ''}`, () => {
  it('finds its place within two seconds and stays there', () => {
    const cuts = [0, 20, 70, 130]; for (const [name, want, least] of [['fast', 60, 1.1], ['medium', 60, 0.7], ['slow', 30, 0.9], ['slower', 30, 0.38]] as const) {
      const r = fresh(60), x = ride(r, { ...PHONES[name], clock, lazy }, 180, cuts), two = x.at(2); expect(two.fps, name).toBe(want); expect(two.pixels, name).toBeGreaterThan(least); expect(x.later, name).toEqual([]);
      expect(x.end.fps, name).toBe(want); expect(x.end.pixels / two.pixels, name).toBeGreaterThan(0.85); expect(x.late, name).toBeLessThan(0.004); expect(x.share, `${name}: the card is not at its limit`).toBeLessThan(0.86); expect(r.slow, name).toBe(false);
    }
  });
  it('lets every picture stay for the same number of refreshes, whatever the screen', () => {
    for (const [hz, phone, want] of [[60, 'medium', 60], [120, 'medium', 60], [120, 'slow', 40], [90, 'medium', 45], [90, 'slower', 30], [120, 'slower', 30], [90, 'fast', 90]] as const) { const x = ride(fresh(hz), { ...PHONES[phone], hz, clock, lazy }, 40); expect(x.end.fps, `${hz} ${phone}`).toBe(want); expect(x.late, `${hz} ${phone}`).toBeLessThan(0.004); expect(x.later, `${hz} ${phone}`).toEqual([]); }
  });
  it('knows a slow processor, for which fewer pixels are of no use', () => {
    for (const cpu of [{ page: 19, driver: 6 }, { page: 8, driver: 21 }]) { const x = ride(fresh(60), { hz: 60, fixed: 3, pixel: 6, ...cpu, clock, lazy }, 60); expect(x.end.fps).toBe(30); expect(x.end.pixels).toBeGreaterThan(1); expect(x.late).toBeLessThan(0.01); }
  });
  it('goes down once or twice when the phone gets hot, to an even thirty with a good picture', () => {
    const x = ride(fresh(60), { hz: 60, page: 5, driver: 5, fixed: 4, pixel: 9, clock, lazy, heat: s => 1 + 0.7 * Math.min(1, Math.max(0, (s - 300) / 60)) }, 480); expect(x.at(300).fps).toBe(60); expect(x.later.length).toBeLessThanOrEqual(3); expect(x.end.fps).toBe(30); expect(x.end.pixels).toBeGreaterThan(0.9); expect(x.late).toBeLessThan(0.01);
  });
  it('does not wobble while the road goes through forests and over open land', () => { const x = ride(fresh(60), { ...PHONES.medium, clock, lazy, load: s => 1 + 0.25 * Math.sin(s / 9) }, 200, [0, 25, 100]); expect(x.later.length).toBeLessThanOrEqual(3); expect(x.late).toBeLessThan(0.01); });
  it('does not react to hitches', () => {
    for (const hitch of [(i: number) => (i % 150 === 149 ? 45 : 0), (i: number) => (i === 400 ? 180 : 0), (i: number) => (i >= 400 && i < 403 ? 60 : 0)]) { const x = ride(fresh(60), { hz: 60, page: 4, driver: 4, fixed: 3, pixel: 5, clock, lazy, hitch }, 30); expect(x.later).toEqual([]); expect(x.end.fps).toBe(60); }
    // models and shaders that arrive during the first seconds
    const x = ride(fresh(60), { ...PHONES.slow, clock, lazy, hitch: (i, s) => (i < 4 ? 200 : s < 3 && i % 9 === 0 ? 60 : 0) }, 60, [0, 10, 58]); expect(x.end.fps).toBe(30); expect(x.end.pixels).toBeGreaterThan(0.7);
  });
});

describe('the rest', () => {
  it('begins where it was last time', () => {
    const a = fresh(60); ride(a, PHONES.slow, 20); const { found } = a; expect(found.fps).toBe(30); const b = fresh(60, found), x = ride(b, PHONES.slow, 60, []); expect(x.changes).toHaveLength(1); expect(x.late).toBe(0); expect(b.found).toEqual(found);
    // on a screen that is twice as fast the picture stays for twice as many refreshes
    const c = fresh(120, found); expect(c.every).toBe(4); expect(c.pixels).toBeCloseTo(found.pixels, 2);
  });
  it('is not taken in by a browser that holds the pictures back', () => { for (const clock of ['card', 'done'] as const) { const r = fresh(60), x = ride(r, { hz: 60, page: 4, driver: 4, fixed: 3, pixel: 6, clock, held: true }, 40); expect(x.end.fps).toBe(30); expect(x.end.pixels).toBeGreaterThan(0.85); expect(x.end.step).toBe(1); expect(x.late).toBeLessThan(0.01); } });
  it('gets up again half a minute after one stumble, and stays down for longer only when it falls again and again', () => {
    for (const clock of ['card', 'done'] as const) for (const [ms, long] of [[33, 0.2], [20, 0.35]] as const) { const x = ride(fresh(60), { ...PHONES.fast, clock, busy: s => (s > 30 && s < 30 + long ? ms : 0) }, 90, [0]); expect(x.at(29).fps).toBe(60); expect(x.at(72).fps, `${clock} ${ms}`).toBe(60); expect(x.end.fps).toBe(60); }
    // too much to do for half of every minute: no more ups and downs than need be
    const y = ride(fresh(60), { ...PHONES.medium, busy: s => (s % 60 > 30 ? 12 : 0) }, 900, [0]); expect(y.later.filter((c, i, all) => i && c.fps !== all[i - 1].fps).length).toBeLessThanOrEqual(9);
  });
  it('does not take a screen that has become slower for a phone that has', () => {
    for (const phone of ['fast', 'medium'] as const) for (const [a, b, least] of [[90, 60, 60], [120, 90, 45], [120, 60, 60], [144, 60, 60]] as const) { const x = ride(fresh(a), { ...PHONES[phone], hz: a, then: [20, b] }, 120, [0, 70]); if (phone === 'fast') expect(x.at(24).fps, `${phone} ${a} ${b}`).toBeGreaterThanOrEqual(least); expect(x.end.fps, `${phone} ${a} ${b}`).toBeGreaterThanOrEqual(least); }
  });
  it('keeps what it has learnt from a fall when it notices that the screen is faster than it thought', () => {
    const x = ride(fresh(120), { hz: 120, page: 12, driver: 13, fixed: 2, pixel: 4, load: s => 1 + 0.15 * Math.sin(s / 7) }, 300, [0, 50, 100, 150, 200, 250]); expect(x.changes.filter((c, i, all) => i && c.fps !== all[i - 1].fps).length).toBeLessThanOrEqual(8);
  });
  it('gives back pixels that did not fit for a while', () => { const r = fresh(60, { fps: 30, pixels: 1.2, step: 1 }); r.limits([0.5, 0.5], 0.3, 0.55); expect(r.pixels).toBe(0.5); r.limits([0.95, 1.3], 0.3, 0.55, 1.2); expect(r.pixels).toBe(1.2); r.limits([0.95, 1.1], 0.3, 0.55); expect(r.pixels).toBe(1.1); });
  it('makes the land richer only in the dark, and takes it back when it does not pay', () => {
    const r = fresh(60), x = ride(r, PHONES.fast, 160, [0, 50, 100, 150]); expect(x.end.step).toBe(3); expect(x.changes.filter((c, i) => i && c.step !== x.changes[i - 1].step).every(c => [50, 100].some(d => c.s >= d && c.s < d + 1))).toBe(true); expect(x.late).toBe(0);
    const y = ride(fresh(60), { hz: 60, page: 4, driver: 4, fixed: 3, pixel: 7.5, dearer: 1.8 }, 160, [0, 50, 100, 150]); expect(y.end.step).toBe(1); expect(y.end.pixels).toBeGreaterThan(1); expect(y.changes.filter(c => c.step === 2)).toHaveLength(1);
  });
  it('makes it poorer when even thirty with the fewest pixels is too much', () => { const r = fresh(60), x = ride(r, { hz: 60, page: 11, driver: 14, fixed: 20, pixel: 55 }, 60, [0]); expect(x.end.step).toBe(0); expect(x.end.fps).toBe(30); expect(x.end.pixels).toBe(0.3); });
  it('asks for a screen with more refreshes where thirty is less than need be, and rides faster once it has it', () => {
    for (const [phone, want, fps] of [[{ hz: 60, page: 5, driver: 5, fixed: 5, pixel: 14 }, 90, 45], [{ ...PHONES.slow, pixel: 16.5 }, 120, 40], [PHONES.slower, 0, 30], [PHONES.fast, 0, 60], [{ hz: 60, page: 21, driver: 6, fixed: 3, pixel: 6 }, 0, 30]] as const) {
      const r = fresh(60); expect(r.faster).toBe(0); ride(r, phone, 30); expect(r.faster).toBe(want); if (!want) { expect(Math.round(1000 / (r.every * r.refresh))).toBe(fps); continue; }
      // the app has asked, the phone has switched over: the next cut shows whether it was worth it
      const x = ride(r, { ...phone, hz: want }, 60, [10], 40000); expect(x.at(9).fps, `${want}`).toBe(30); expect(x.end.fps, `${want}`).toBe(fps); expect(x.late, `${want}`).toBeLessThan(0.01); expect(r.faster).toBe(0); expect(fresh(60, r.found).found.fps).toBe(30);
    }
    const calm = fresh(60); calm.aim(30); ride(calm, PHONES.slow, 30); expect(calm.faster).toBe(0);          // who wants thirty has them
  });
  it('sees that a picture takes more than a second, and does not take that for a hidden page', () => {
    const r = fresh(60), x = ride(r, { hz: 60, page: 20, driver: 40, fixed: 300, pixel: 900 }, 60, [0]); expect(x.end.pixels).toBe(0.3); expect(x.end.step).toBe(0); expect(r.slow).toBe(true); expect(x.at(20).pixels).toBeLessThan(0.4);
  });
  it('listens to what the player wants', () => { const r = fresh(120); r.aim(30); const x = ride(r, { ...PHONES.fast, hz: 120 }, 20); expect(x.end.fps).toBe(30); r.aim(120); expect(ride(r, { ...PHONES.fast, hz: 120 }, 20, [0], 30000).end.fps).toBe(120); });
  it('stays calm when nobody asks, and after the page was hidden', () => {
    const r = fresh(60), was = r.found; for (let i = 0; i < 500; i++) r.drew(90, 90, true); expect(r.found).toEqual(was);
    ride(r, PHONES.medium, 20); const { found } = r; expect(r.due(90000)).toBe(true); r.drew(500, 500, true); ride(r, PHONES.medium, 10, [], 90000); expect(r.found).toEqual(found);
  });
  it('keeps to its limits', () => { const r = fresh(60, { fps: 60, pixels: 2, step: 2 }); expect(r.pixels).toBe(1.6); r.limits([0.3, 0.38, 0.38, 0.38], 0.1, 0.2); expect(r.pixels).toBe(0.38); ride(r, { ...PHONES.slower, pixel: 900 }, 10); expect(r.pixels).toBeGreaterThanOrEqual(0.1); });
});
