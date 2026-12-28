/** The speed test on phones that only exist here: does it find out what they are like? tools/speed.mjs runs it in a real browser. */
import { describe, expect, it } from 'vitest';
import { type Choice, type Facts, type Place, type Report, COSTS, type CostId, DEEDS, LETTER, PLAN, SECONDS, type Stage, choose, createBench, judge, letter, roomOn, systemOf, words } from '../../src/app/bench.ts';
import type { Card } from '../../src/app/card.ts';
import type { Part } from '../../src/engine/without.ts';

type Costs = Record<Exclude<Part, 'passes'> | 'sky', number>;
/** ms of the card and of the page for every part of a picture, `things` without their leaves. `wide`: share of the card's work that goes with the number of pixels. `driver`: ms between page and card. */
interface MadeUp { hz: number; card: Costs; tell: Costs; ride: number; figures: number; choose: number; words: number; wide?: number; driver?: number; clock?: boolean; noise?: number; /** So much slower at the end. */ heat?: number; /** The browser shows only every so manieth picture. */ saver?: number; /** ms that a message is on its way, and for one bite of the mill. */ way?: number; chew?: number; /** The page cannot go on before the card has taken the picture. */ blocks?: boolean; /** ms for corners. Chips of phones work off those first, in a half of their own, while the other half still paints the picture before. */ corners?: Costs; /** ms of the card for the sea where the land is missing and the sea is not. */ behind?: number; /** ms until all of the land is there. */ land?: number }
const PHONE: MadeUp = { hz: 60, card: { ground: 9.6, sea: 0.2, shadows: 3, things: 2, leaves: 4, grass: 2.6, riders: 0.9, rest: 1, sky: 2 }, tell: { ground: 0.25, sea: 0.05, shadows: 1.5, things: 0.8, leaves: 0.7, grass: 0.9, riders: 0.6, rest: 0.5, sky: 0.4 }, behind: 5, ride: 1.5, figures: 2, choose: 2.4, words: 1.2 };
const times = (c: Costs, k: number): Costs => Object.fromEntries(Object.entries(c).map(([n, v]) => [n, v * k])) as Costs, sum = (c: Costs) => Object.values(c).reduce((a, b) => a + b, 0);

/** `farthest`: seconds of riding between two visits to the beginning of the road, at most. */
function measure(p: MadeUp): { report: Report; seconds: number; seen: string[]; longest: number; farthest: number } {
  let t = 0, driver = 0, front = 0, chip = 0, stage: Stage = PLAN[0], seed = 5, v = 0, longest = 0, gone = 0, farthest = 0; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647 - 0.5; }, about = (ms: number) => ms * (1 + (p.noise ?? 0.05) * 2 * rnd()), flying: number[] = [], news: { at: number; tell(): void }[] = [], afters: (() => void)[] = [], seen: string[] = [];
  const of = (c: Costs) => Object.entries(c).reduce((a, [k, ms]) => a + (stage.out.has(k as Part) || stage.out.has('passes') ? 0 : ms), 0), total = SECONDS * 1000; let clock = 0;
  const picture = () => {
    const from = t; t += about(p.choose + of(p.tell)); if (stage.out.has('passes')) return; const wide = p.wide ?? 0.7, work = about((of(p.card) + (stage.out.has('ground') && !stage.out.has('sea') ? p.behind ?? 0 : 0)) * (1 - wide + wide * stage.pixels) * (1 + (p.heat ?? 0) * Math.min(1, t / total)));
    driver = Math.max(Math.max(driver, from) + about(p.driver ?? 0), t); if (p.corners) { front = Math.max(front, from) + about(of(p.corners)); chip = Math.max(chip, front); } chip = Math.max(Math.max(chip, from) + work, driver); clock += work;
  };
  const card: Card = { clock: !!p.clock, free() { /* nothing to give back */ }, time(chew, draw, done) { const from = t; chip = Math.max(chip, t) + chew * (p.chew ?? 0.31); clock = 0; const start = t; draw(() => {}); const told = t - start, at = Math.max(t, chip) + (p.way ?? 1.5) + 1 + rnd(), ms = clock; news.push({ at, tell: () => done({ told, total: at - from, card: p.clock && ms ? ms : null }) }); } };
  const bench = createBench({ now: () => t, card, after: f => { afters.push(f); }, change: s => { stage = s; seen.push(s.id); }, ...(p.land ? { ready: () => t > p.land! } : {}) });
  for (let guard = 0; !bench.over; guard++) {
    if (guard > 100000) throw new Error('it never ends'); const each = 1000 / p.hz * (p.saver ?? 1); let at = Math.max((v + 1) * each, t); if (flying.length > 1) at = Math.max(at, flying.shift()!); v = Math.ceil(at / each - 1e-6); at = v * each;
    news.sort((a, b) => a.at - b.at); while (news.length && news[0].at <= at) { t = Math.max(t, news[0].at); news.shift()!.tell(); } t = Math.max(t, at); const now = t, go = bench.turn();
    if (go) { gone = go.fresh ? 0 : gone + go.dt; farthest = Math.max(farthest, gone); t += about(p.ride); bench.mark(); t += about(p.figures); bench.mark(); const waits = news.length; bench.draw(picture); if (news.length === waits) flying.push(chip); else flying.length = 0; }
    if (!stage.bare) t += about(p.words); if (p.blocks && go && flying.length > 1) t = Math.max(t, flying[flying.length - 2]); for (const f of afters.splice(0)) f(); longest = Math.max(longest, t - now);
  }
  return { report: judge(bench.taken), seconds: t / 1000, seen, longest, farthest };
}
/** What each line of the report has to say about such a phone. */
const truth = (c: Costs): Record<CostId, number> => ({ ground: c.ground + c.sea, shadows: c.shadows, things: c.things + c.leaves, leaves: c.leaves, grass: c.grass, riders: c.riders, rest: c.rest, empty: c.sky });
/** The rest is what is left when all others are taken away, and their errors add up in it. */
const near = (got: Record<CostId, { card: number }>, want: Record<CostId, number>, room: number, why = '') => { for (const id of COSTS) expect(Math.abs(got[id].card - want[id]), `${why} ${id}: ${got[id].card.toFixed(2)} instead of ${want[id].toFixed(2)}`).toBeLessThan(id === 'rest' ? room * 2.2 : room); };

describe('the speed test', () => {
  it('goes through all of the plan in 20 to 25 seconds, on fast phones and slow ones', () => {
    expect(SECONDS).toBeGreaterThan(20); expect(SECONDS).toBeLessThan(23); expect(PLAN.map(s => s.id)).toEqual(['all', 'half', 'shadows', 'things', 'leaves', 'grass', 'ground', 'riders', 'empty', 'still', 'bare', 'again']);
    for (const k of [0.15, 0.5, 1, 2]) { const m = measure({ ...PHONE, card: times(PHONE.card, k) }); expect(m.seen).toEqual(PLAN.map(s => s.id)); expect(m.seconds, `${k}`).toBeGreaterThan(20); expect(m.seconds, `${k}`).toBeLessThan(25); }
    expect(measure({ ...PHONE, card: times(PHONE.card, 12) }).seconds).toBeLessThan(75);          // three pictures a second, and it still comes to an end
  });
  it('never rides beyond its piece of road, and counts the pictures also of whoever needs seconds for one', () => {
    for (const k of [0.15, 1, 3, 45]) expect(measure({ ...PHONE, card: times(PHONE.card, k) }).farthest, `${k}`).toBeLessThan(2.45);
    for (const [k, title] of [[45, '1 picture a second'], [110, 'Less than one picture a second']] as const) { const { report: r } = measure({ ...PHONE, card: times(PHONE.card, k) }); expect(Math.abs(r.rate * k * sum(PHONE.card) / 1000 - 1), `${k}: ${r.rate}`).toBeLessThan(0.35); for (const s of PLAN) expect(r.rates[s.id], `${k} ${s.id}`).toBeGreaterThan(0.2); expect(r.holds).toBe('card'); expect(words(r, null, true).title).toBe(title); }
  });
  it('finds what every part costs the card, without its clock and with it', () => {
    for (const clock of [false, true]) { const { report: r } = measure({ ...PHONE, clock }); expect(r.clock).toBe(clock); near(r.costs, truth(PHONE.card), 0.7, clock ? 'clock' : 'fences'); expect(Math.abs(r.first.card - sum(PHONE.card))).toBeLessThan(1); expect(r.holds).toBe('card'); expect(r.most).toBe('ground'); expect(Math.abs(r.rate - 1000 / sum(PHONE.card))).toBeLessThan(3); }
  });
  it('the parts add up to the whole picture', () => { const { report: r } = measure(PHONE), all = (r.first.card + r.last.card) / 2; expect(COSTS.filter(c => c !== 'leaves').reduce((a, c) => a + r.costs[c].card, 0)).toBeCloseTo(all, 5); expect(Math.abs(r.costs.rest.card - PHONE.card.rest)).toBeLessThan(1.5); expect(DEEDS.reduce((a, d) => a + r.deeds[d], 0)).toBeCloseTo((r.first.page + r.last.page) / 2, 0); });
  it('looks behind the screen: a phone that has time to spare is still measured', () => {
    const fast = { ...PHONE, card: times(PHONE.card, 0.4), tell: times(PHONE.tell, 0.3) }, { report: r } = measure(fast); expect(r.rate).toBeCloseTo(60, 0); expect(r.hz).toBe(60); expect(r.holds).toBe('screen'); near(r.costs, truth(fast.card), 0.5); expect(r.most).toBe('ground');
    for (const hz of [90, 120, 144]) expect(measure({ ...fast, hz, card: times(PHONE.card, 0.15), ride: 0.4, figures: 0.4, choose: 0.5, words: 0.3, tell: times(PHONE.tell, 0.3) }).report.hz).toBe(hz);
  });
  it('knows a slow page from a slow card, and says what keeps the page busy', () => {
    const { report: r } = measure({ ...PHONE, card: times(PHONE.card, 0.35), tell: times(PHONE.tell, 3), choose: 4 }); expect(r.holds).toBe('page'); expect(r.most).toBe('tell'); for (const [d, ms] of [['ride', 1.5], ['figures', 2], ['choose', 4], ['tell', sum(PHONE.tell) * 3], ['words', 1.2]] as const) expect(Math.abs(r.deeds[d] - ms), d).toBeLessThan(0.7);
    expect(Math.abs(r.costs.shadows.page - PHONE.tell.shadows * 3)).toBeLessThan(0.5); expect(r.first.card).toBeLessThan(r.first.page);
  });
  it('knows when it is the driver between them, if the card has a clock', () => { const { report: r } = measure({ ...PHONE, clock: true, card: times(PHONE.card, 0.4), driver: 27 }); expect(r.holds).toBe('driver'); expect(Math.abs(r.first.card - sum(PHONE.card) * 0.4)).toBeLessThan(0.6); });
  it('is not misled by a phone that has more to do with corners than with pixels', () => {
    const corners = { ground: 11.8, sea: 0.2, shadows: 6, things: 5, leaves: 3, grass: 2, riders: 1, rest: 0.5, sky: 0 }, { report: r } = measure({ ...PHONE, card: times(PHONE.card, 0.5), corners }); expect(Math.abs(r.rate - 1000 / sum(corners))).toBeLessThan(3); expect(Math.abs(r.pace - sum(corners))).toBeLessThan(2.5); expect(r.holds).toBe('driver'); expect(r.most).toBe('ground');
    const c = choose(r, PLACE); expect(c.rate).toBe(30); expect(c.step).toBeLessThan(2); expect(words(r, c, true).lines[0]).toMatch(/between the processor and the graphics chip.*The ground takes the most time/); expect(measure({ ...PHONE, corners: times(corners, 0.5) }).report.holds).toBe('card');
  });
  it('does not take the time in which the page waits for the card for work of the page', () => { const { report: r } = measure({ ...PHONE, blocks: true }); expect(r.holds).toBe('card'); expect(r.most).toBe('ground'); expect(Math.abs(r.deeds.words - PHONE.words)).toBeLessThan(0.3); expect(r.first.page).toBeLessThan(15); });
  it('waits for the rest of the land, but not for ever', () => { const m = measure({ ...PHONE, land: 9000 }), n = measure(PHONE); expect(m.seconds - n.seconds).toBeGreaterThan(7.5); expect(m.seconds - n.seconds).toBeLessThan(10); near(m.report.costs, truth(PHONE.card), 0.8); expect(measure({ ...PHONE, land: 1e9 }).seconds).toBeLessThan(70); });
  it('does not blame the phone when the browser holds the pictures back', () => { const { report: r } = measure({ ...PHONE, card: times(PHONE.card, 0.3), saver: 2 }); expect(r.rate).toBeCloseTo(30, 0); expect(r.holds).toBe('other'); expect(r.hz).toBe(60); });
  it('is not fooled by a phone that grows hot and slow on the way', () => { const { report: r } = measure({ ...PHONE, heat: 0.4 }); expect(r.last.card / r.first.card).toBeGreaterThan(1.25); near(r.costs, truth(times(PHONE.card, 1.2)), 1.8); expect(r.costs.ground.card).toBeGreaterThan(9.8); expect(r.costs.rest.card).toBeGreaterThan(-0.5); });
  it('names a part that somebody can do something about, however much is left over', () => { const { report: r } = measure({ ...PHONE, card: { ...PHONE.card, rest: 14 } }); expect(r.costs.rest.card).toBeGreaterThan(r.costs.ground.card); expect(r.most).toBe('ground'); });
  it('nor by single hitches', () => { const { report: r } = measure({ ...PHONE, noise: 0.25 }); near(r.costs, truth(PHONE.card), 2.2); expect(r.most).toBe('ground'); });
});

const report = (card: number, page = 6, o: Partial<Report> & { wide?: number } = {}): Report => ({ ...measure(PHONE).report, rate: Math.min(60, 1000 / Math.max(card, page)), hz: 60, first: { card, page }, last: { card, page }, half: { card: card * (1 - (o.wide ?? 0.7) / 2), page }, ...o });
const PLACE: Place = { pixels: roomOn(1830 * 824), least: 0.5, top: 3, aim: 60 };
describe('the picture it chooses', () => {
  it('fits into the time there is', () => {
    for (const card of [6, 12, 18, 25, 32, 40, 60]) for (const wide of [0.3, 0.6, 0.9]) { const c = choose(report(card, 6, { wide }), PLACE), k = c.scale ** 2 * PLACE.pixels[c.step] / PLACE.pixels[1], ms = card * wide * k + card * (1 - wide) * [0.8, 1, 1.2, 1.5][c.step]; if (c.scale > 0.5) expect(ms, `${card} ${wide} ${JSON.stringify(c)}`).toBeLessThan(1000 / c.rate); expect(c.scale).toBeGreaterThanOrEqual(0.5); expect(c.scale).toBeLessThanOrEqual(1); }
  });
  it('is never coarser on a faster phone', () => { let was = Infinity; for (const card of [4, 6, 8, 10, 13, 16, 20, 25, 30, 36, 44, 55, 70]) { const c = choose(report(card), PLACE), fine = c.scale * Math.sqrt(PLACE.pixels[c.step]) * (c.rate > 45 ? 10 : 1); expect(fine, `${card}: ${JSON.stringify(c)}`).toBeLessThanOrEqual(was * (c.rate > 45 ? 1.001 : 1.3)); was = fine; } expect(choose(report(4), PLACE)).toEqual({ step: 3, scale: 1, pixels: PLACE.pixels[3], rate: 60 }); });
  it('is made for an even 30 where 60 would be too coarse, and for what the screen can do in whole refreshes', () => {
    expect(choose(report(14), PLACE).rate).toBe(60); const c = choose(report(38), PLACE); expect(c.rate).toBe(30); expect(c.scale * Math.sqrt(PLACE.pixels[c.step] / PLACE.pixels[3])).toBeGreaterThan(0.66); expect(choose(report(26, 9, { hz: 120, wide: 0.5 }), PLACE).rate).toBe(40); expect(choose(report(5), { ...PLACE, aim: 30 }).rate).toBe(30);
    expect(choose(report(9, 22), PLACE).rate).toBe(30);                                              // a slow page cannot be helped with fewer pixels
  });
  it('promises no more than the driver can do: fewer pixels are of no use to it, a simpler land is', () => {
    const r = measure({ ...PHONE, clock: true, card: times(PHONE.card, 0.4), driver: 27 }).report, c = choose(r, PLACE); expect(r.holds).toBe('driver'); expect([c.rate, c.scale]).toEqual([30, 1]); expect(c.step).toBeLessThan(2); expect(choose({ ...r, pace: 200 }, PLACE).rate).toBe(0); expect(choose({ ...r, pace: 9 }, PLACE).rate).toBe(60);
  });
  it('is the least there is for a phone that cannot do it at all, and never more than its memory holds', () => { const least = choose(report(400), PLACE); expect(least).toEqual({ step: 0, scale: 0.5, pixels: PLACE.pixels[0] / 4, rate: 0 }); expect(words(report(900), least, true)).toMatchObject({ title: '1 picture a second', lines: [expect.any(String), expect.stringMatching(/^Even the simplest/)] }); expect(choose(report(3), { ...PLACE, top: 1 }).step).toBe(1); });
  it('counts on the heat', () => { const cool = report(12), c = choose(cool, PLACE), w = choose({ ...cool, last: { card: 16, page: 6 } }, PLACE); expect([c.rate, w.rate]).toEqual([60, 60]); expect(w.scale ** 2 * PLACE.pixels[w.step]).toBeLessThan(c.scale ** 2 * PLACE.pixels[c.step] * 0.9); });
});

const FACTS: Facts = { version: '0.1.0 (523455)', chip: 'ANGLE (ARM, Mali-G57 MC2, OpenGL ES 3.2 v1.r38p1-01eac0.c1a71ccca2acf211eb87c5db5322f569)', way: 'WebGL 2', has: ['clip control', 'small floats', 'ASTC', 'ETC2'], lacks: ['timer'], system: 'Android 14, web view 131.0.6778.135', cores: 8, memory: 4, screen: [2400, 1080], drawn: [1600, 720], quality: 'low', was: 'detail 1, 50 %' };
describe('what it says', () => {
  const r = measure(PHONE).report, c: Choice = { step: 1, scale: 0.84, pixels: 811440, rate: 60 };
  it('is one number and two sentences for the person', () => {
    const w = words(r, c, true); expect(w.title).toMatch(/^(39|40) pictures a second$/); expect(w.lines[0]).toBe('The screen of your phone could show 60. It is the graphics chip that needs longer. The ground takes the most time.'); expect(w.lines[1]).toBe('The picture is set to that now: detail 2 of 4, 84 % of the width and height, for an even 60.');
    expect(words({ ...r, holds: 'screen', could: 95 }, null, false).lines).toEqual(['That is all that the screen of your device can show. There would be time for 95. The ground takes the most time.']); expect(words({ ...r, holds: 'page', most: 'tell' }, null, true).lines[0]).toMatch(/processor.*Telling the graphics chip/); expect(words({ ...r, holds: 'other' }, null, true).lines[0]).toMatch(/battery saver/);
  });
  it('has a line for every part in the text that is sent, and room to spare in Android\'s share sheet', () => {
    const t = letter(r, FACTS, c); for (const x of ['Duskline 0.1.0 (523455)', 'ANGLE (ARM, Mali-G57 MC2, OpenGL ES 3.2 v1.r38p1)', 'WebGL 2 with clip control, small floats, ASTC, ETC2, without timer', 'Android 14, web view 131.0.6778.135, 8 cores, 4 GB', 'Screen 2400 x 1080, 60 a second. Drawn 1600 x 720', 'Held back by the graphics chip', 'by fences', 'Set to detail 2 of 4, 84 %, 0.81 million pixels, 60 a second. It was detail 1, 50 %']) expect(t).toContain(x);
    for (const x of ['everything', 'half of the pixels', 'ground and sea', 'shadows', 'trees and houses', '- leaves of that', 'grass', 'riders and cars', 'rest and overlaps', 'sky and passes']) expect(t, x).toMatch(new RegExp(`^${x} -?[\\d.]+ / -?[\\d.]+`, 'm')); expect(Number(/^ground and sea ([\d.]+)/m.exec(t)![1])).toBeCloseTo(PHONE.card.ground + PHONE.card.sea, -0.2);
    expect(t.length).toBeLessThan(1600); const big = Object.fromEntries(COSTS.map(k => [k, { card: -1234.56, page: -1234.56 }])) as Report['costs']; expect(letter({ ...r, costs: big, first: big.rest, last: big.rest, half: big.rest }, { ...FACTS, chip: 'x'.repeat(900) }, c).length).toBeLessThanOrEqual(LETTER);
  });
  it('knows Android and the web view from what they say about themselves, also where they hide it', () => {
    const wv = 'Mozilla/5.0 (Linux; Android 14; SM-A155F Build/UP1A.231005.007; wv) AppleWebKit/537.36 (KHTML, like Gecko) Version/4.0 Chrome/131.0.6778.135 Mobile Safari/537.36'; expect(systemOf(wv)).toBe('Android 14, web view 131.0.6778.135'); expect(systemOf(wv)).not.toContain('SM-');
    const k = 'Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Mobile Safari/537.36'; expect(systemOf(k)).toBe('Android 10, Chrome 143'); expect(systemOf(k, { platform: 'Android', platformVersion: '15.0.0' })).toBe('Android 15, Chrome 143'); expect(systemOf(k.replace('Chrome/143.0.0.0', 'SamsungBrowser/28.0 Chrome/130.0.0.0'))).toBe('Android 10, Samsung Internet 28');
    expect(systemOf('Mozilla/5.0 (iPhone; CPU iPhone OS 18_2 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.2 Mobile/15E148 Safari/604.1')).toBe('iOS 18.2, Safari 18.2'); expect(systemOf('Mozilla/5.0 (X11; Linux x86_64; rv:140.0) Gecko/20100101 Firefox/140.0')).toBe('Linux, Firefox 140'); expect(systemOf('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36 Edg/143.0.0.0')).toBe('Windows, Edge 143');
  });
});
