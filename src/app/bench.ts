/** The speed test. Nobody who works on this game has every phone, so the game measures by itself: it rides one and the same piece of road again and again, each time without another part of the
 *  picture, and what a picture costs less then is what that part costs on this very phone.
 *
 *  A screen shows sixty pictures a second and not one more, so a phone that needs 5 ms looks the same there as one that needs 16. That is why every stage is measured in two ways. First with one picture
 *  at each refresh, as in a ride: that tells the pace, and what the page does for a picture. Then with rows for which only the card is waited for. The card gets something to chew first, always the same,
 *  so that all pictures of the row lie ready before it comes to them and it never waits for the page. A row with two pictures takes longer than one with none, and that is what two pictures cost the card,
 *  however slow the page is and however long messages are on their way. And a card that is never idle does not turn its clock down.
 *
 *  No browser in here: clock, card and picture come from outside, so tests can put a made-up phone in their place. */
import { STEPS } from '../engine/quality.ts';
import type { Part, Parts } from '../engine/without.ts';
import type { Card, Work } from './card.ts';

/* ---------- the plan ---------- */

export type StageId = 'all' | 'half' | 'shadows' | 'things' | 'leaves' | 'grass' | 'ground' | 'riders' | 'empty' | 'still' | 'bare' | 'again';
export interface Stage { readonly id: StageId; /** Stands on the screen meanwhile. */ readonly says: string; readonly out: Parts; /** Share of the pixels that is drawn. */ readonly pixels: number; /** The interface is hidden. */ readonly bare: boolean; /** ms with one picture at each refresh. */ readonly ride: number }
const EVERY: readonly Part[] = ['shadows', 'things', 'leaves', 'riders', 'ground', 'sea', 'grass', 'rest'], stage = (id: StageId, says: string, out: readonly Part[] = [], o: Partial<Stage> = {}): Stage => ({ id, says, out: new Set(out), pixels: 1, bare: false, ride: 500, ...o });
/** Everything comes twice, first and last: a phone that grows hot becomes slower on the way, and then both ends together say what the whole picture took at any moment between them. */
export const PLAN: readonly Stage[] = [
  stage('all', 'Everything as it is', [], { ride: 1500 }), stage('half', 'Half of the pixels', [], { pixels: 0.5 }), stage('shadows', 'No shadows', ['shadows']), stage('things', 'No trees, no houses', ['things', 'leaves']), stage('leaves', 'No leaves', ['leaves']),
  // without the land one would look at the sea, which lies below all of it and is no cheaper to paint. So it goes as well
  stage('grass', 'No grass', ['grass']), stage('ground', 'No ground, no sea', ['ground', 'sea']), stage('riders', 'No riders, no cars', ['riders']), stage('empty', 'Only the sky', EVERY), stage('still', 'Nothing is drawn', [...EVERY, 'passes']),
  stage('bare', 'No words, no numbers', [], { bare: true }), stage('again', 'Everything once more'),
];
/** The way of drawing that is measured is always the same, or two phones could not be compared: the step of the light way that a phone begins with (quality.ts), and all pixels that it has there. */
export const STEP = 1;
/** A straight piece of road with everything in the picture: village, trees, grass, hills. Seed and race clock (ms) put a rival, another one farther off and a car ahead of the rider. Metres along and across the road, m/s. */
export const COURSE = { seed: 9, clock: 116200, s: 1835, d: 1.6, v: 17 };
/** ms: until things have settled after a change, and before the very first stage; what the first one needs beyond the others; rows; the longest that a slow phone may take for either way of measuring; and the ride to the end of that piece of road. */
const SETTLE = 300, LEAD = 1000, FIRST = 700, ROWS = 850, MOST = 4000, ROAD = 2300, /** Longest wait for the rest of the land. */ LAND = 40000;
/** What the card chews before a row, in ms: at least this, at most that, and otherwise so many times what the page needs for telling one picture. */
const CHEW = [36, 90, 2.6], MOUTHFULS = 4000;
const length = (i: number): number => (i ? SETTLE : LEAD + FIRST) + PLAN[i].ride + ROWS;
export const SECONDS = PLAN.reduce((a, _, i) => a + length(i), 0) / 1000;

/* ---------- the ride through it ---------- */

/** A row of `n` pictures; `chew`: how much the card had to do before them. */
export interface Row extends Work { n: number; chew: number }
/** Single times of one stage, all in ms. With one picture at each refresh: from one to the next; what the page does for it, all in all; and of that the ride, the figures, and telling the card. */
export interface Taken { gaps: number[]; page: number[]; ride: number[]; figures: number[]; tell: number[]; rows: Row[] }
export interface Hands {
  now(): number; card: Card;
  /** Calls back once the browser has finished this refresh, with the interface, its layout and its painting. */ after(then: () => void): void;
  /** From now on it is drawn like this. */ change(s: Stage): void;
  /** All of the land has arrived. What still comes in would cost time of its own, and what is missing none. */ ready?(): boolean;
}
export interface Bench {
  readonly stage: Stage; /** It has not begun yet, because a part of the land is still on its way. */ readonly waits: boolean; /** 0..1 */ readonly progress: number; readonly over: boolean; readonly taken: Readonly<Record<StageId, Taken>>;
  /** Once a refresh, before anything else: how many seconds to ride on, and whether to go back to the beginning of the road first. null: the card is still busy, nothing moves and nothing is drawn. */
  turn(): { dt: number; fresh: boolean } | null;
  /** The ride has moved on; and once more when all figures stand where they belong. */ mark(): void;
  /** In place of the engine's own way: draws the picture as often as it is wanted. */ draw(picture: () => void): void;
}
/** The one in the middle: a hitch among them changes nothing. */
const middle = (a: readonly number[]): number => { const s = [...a].sort((x, y) => x - y), i = s.length >> 1; return s.length ? s.length % 2 ? s[i] : (s[i - 1] + s[i]) / 2 : 0; };

export function createBench({ now, card, after, change, ready }: Hands): Bench {
  const taken = Object.fromEntries(PLAN.map(s => [s.id, { gaps: [], page: [], ride: [], figures: [], tell: [], rows: [] }])) as unknown as Record<StageId, Taken>, marks: number[] = [];
  let k = -1, how: 'settle' | 'ride' | 'rows' = 'settle', since = 0, began = 0, gone = 0, last = 0, rode = 0, seen = 0, ago = 0, past = 0, busy = false, over = false, chew = 4, tries = 0, waits = !!ready, wanted: { n: number; chew: number } | null = null;
  const go = (to: typeof how, t: number) => { how = to; since = t; seen = 0; }, count = (rows: readonly Row[], n: number, chewed: boolean) => rows.reduce((a, r) => a + (r.n === n && r.chew > 0 === chewed ? 1 : 0), 0);
  const row = (w: { n: number; chew: number }, draw: (next: () => void) => void, then: (r: Row) => void) => { busy = true; card.time(w.chew, draw, r => { busy = false; then({ ...w, ...r }); }); };
  /** The next row, or null when there are enough of them. */
  const next = (rows: readonly Row[], ms: number): { n: number; chew: number } | null => {
    // at the very beginning: how much it takes until the card has chewed long enough
    if (!k && tries < 7) return { n: 0, chew };
    // then a few rows with nothing to chew, two pictures and four: there the slowest of page, driver and card sets the pace, as in a ride
    const two = k ? 0 : count(rows, 2, false), four = k ? 0 : count(rows, 4, false); if (!k && (ms < MOST / 2 ? two < 3 || four < 3 : !two || !four)) return { n: two > four ? 4 : 2, chew: 0 };
    const none = count(rows, 0, true), some = rows.length - none - two - four; if ((ms >= ROWS + (k ? 0 : FIRST) && none >= 3 && some >= 3) || (ms >= (k ? 1 : 1.5) * MOST && none > 0 && some > 0)) return null; if (none <= some) return { n: 0, chew };
    // even numbers, because some of the work is done in every other picture only
    const quiet = middle(rows.filter(r => !r.n).map(r => r.total)), full = rows.filter(r => r.n && r.chew), one = middle(full.map(r => (r.total - quiet) / r.n)), told = middle(full.map(r => r.told / r.n)); return { n: full.length && one < 7 && 4 * told < quiet ? 4 : 2, chew };
  };
  const scale = (r: Row) => { const [least, most, times] = CHEW, want = Math.min(most, Math.max(least, times * middle(taken.all.tell))); tries = Math.abs(r.total / want - 1) < 0.15 || (chew === 1 && r.total > want) || chew === MOUTHFULS ? 7 : tries + 1; if (tries < 7) chew = Math.round(Math.min(MOUTHFULS, Math.max(1, chew * Math.min(12, want / Math.max(1, r.total))))); };
  return {
    get stage() { return PLAN[Math.max(0, Math.min(k, PLAN.length - 1))]; }, get over() { return over; }, get waits() { return waits; }, taken,
    get progress() { return over ? 1 : k < 0 || waits ? 0 : (past + Math.min(length(k), now() - began)) / SECONDS / 1000; },
    turn() {
      if (busy || over) return null; const t = now(), gap = t - last, s = PLAN[k], ms = t - since; last = t; marks.length = 0; marks.push(t); wanted = null;
      if (how === 'rows') {
        const o = taken[s.id], w = next(o.rows, ms); if (w && !w.n) { row(w, () => { /* only what there is to chew */ }, r => { if (!k && tries < 7) scale(r); else o.rows.push(r); }); return null; } wanted = w;
      }
      if (!s || (how === 'rows' && !wanted)) {
        if (s) past += length(k); if (++k === PLAN.length) { over = true; return null; }
        change(PLAN[k]); began = last = rode = now(); gone = ago = 0; waits &&= !ready!(); go('settle', began); return { dt: 0, fresh: true };
      }
      if (waits) { waits = !ready!() && ms < LAND; if (!waits) { began = t; go('settle', t); } }
      const fresh = gone > ROAD; ago = fresh ? 0 : ago + 1;
      if (how === 'settle') { if (!waits && t - since >= (k ? SETTLE : LEAD) && seen >= (t - since > 1500 ? 2 : 3)) go('ride', t); }
      else if (how === 'ride') {
        if (ago > 1 && seen) taken[s.id].gaps.push(gap);                               // the way back to the beginning is no part of a ride
        // before the first row the card has to finish what it was told so far
        if ((ms >= s.ride && seen >= 6) || ms >= MOST) { go('rows', t); row({ n: 0, chew: 0 }, () => { /* nothing more */ }, () => { since = now(); }); return null; }
      }
      // by the time that was ridden and not by the clock: a slow phone rides slower as well, and would begin anew with every other picture
      const dt = fresh ? 0 : Math.min(0.1, (t - rode) / 1000); rode = t; gone = fresh ? 0 : gone + dt * 1000; return { dt, fresh };
    },
    mark() { marks.push(now()); },
    draw(picture) {
      const o = taken[PLAN[k].id]; seen++;
      if (wanted) { const w = wanted; row(w, then => { for (let i = 0; i < w.n; i++) { picture(); then(); } }, r => { o.rows.push(r); }); return; }
      const from = now(); picture(); const to = now(); if (how !== 'ride') return; const [t0, t1 = from, t2 = from] = marks;
      after(() => { o.page.push(now() - t0); o.ride.push(t1 - t0); o.figures.push(t2 - t1); o.tell.push(to - from); });
    },
  };
}

/* ---------- what the times say ---------- */

const sum = (a: readonly number[]): number => a.reduce((x, y) => x + y, 0), clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
/** One stage. ms for one picture, if nothing else is said. */
export interface Found {
  /** Pictures a second. */ rate: number; /** Between two of them, usually and at most, and the share of those that came late. */ gap: number; longest: number; late: number; ride: number; figures: number; tell: number; /** What is left of the page's time: interface, layout, painting, and where the card is slow also waiting for it. */ words: number;
  /** The card, by the rows and by its own clock. */ card: number; clock: number | null; /** One more picture where nobody waits for anything: the slowest of page, driver and card. 0: not measured. */ pace: number;
}
export function reduce({ gaps, page, ride, figures, tell, rows }: Taken): Found {
  const gap = middle(gaps), full = rows.filter(r => r.chew && r.n), known = full.filter(r => r.card !== null), more = (a: readonly Row[], b: readonly Row[]) => middle(a.flatMap(x => b.map(y => (y.total - x.total) / (y.n - x.n)))), plain = (n: number) => rows.filter(r => !r.chew && r.n === n);
  return { rate: gaps.length ? 1000 * gaps.length / sum(gaps) : 0, gap, longest: Math.max(0, ...gaps), late: gaps.length ? gaps.filter(g => g > gap * 1.5).length / gaps.length : 0, ride: middle(ride), figures: middle(figures), tell: middle(tell), words: Math.max(0, middle(page.map((p, i) => p - ride[i] - figures[i] - tell[i]))),
    card: more(rows.filter(r => r.chew && !r.n), full), clock: known.length * 2 > full.length ? middle(known.map(r => r.card! / r.n)) : null, pace: more(plain(2), plain(4)) };
}

/** Parts of a picture in the order of the report; `ground` with the sea, `things` with their leaves, `leaves` once more by themselves, `empty`: sky, glow and passes that every picture needs, `rest`: what is left of the whole picture, glass, wires and sparks, and what lay hidden: whoever goes
 *  uncovers what is behind him, and that has to be painted then, so every part comes out a little too cheap. */
export const COSTS = ['ground', 'shadows', 'things', 'leaves', 'grass', 'riders', 'rest', 'empty'] as const;
export type CostId = typeof COSTS[number];
/** What the page does for a picture: the ride itself, moving the figures, choosing what is seen, telling the card, and words and numbers over the picture. */
export const DEEDS = ['ride', 'figures', 'choose', 'tell', 'words'] as const;
export type DeedId = typeof DEEDS[number];
export interface Both { card: number; page: number }
export interface Report {
  /** Pictures a second in the ride, those that the screen shows at most, and those there would be if it showed all. */ rate: number; hz: number; could: number; late: number; longest: number;
  /** A whole picture, before and after all the rest. */ first: Both; last: Both; half: Both; costs: Record<CostId, Both>; deeds: Record<DeedId, number>; rates: Record<StageId, number>;
  /** The card has told the times itself. */ clock: boolean; /** The slowest of page, driver and card for one picture. */ pace: number;
  /** What holds the picture back: nothing but the screen, the card, the page, what lies between them, or something else, as a phone that saves its battery. Between them is the driver, and with many chips of phones the half
   *  of the card that works off the corners: it is done with them while the other half still chews, so the rows do not see it, only the pace does. */ holds: 'screen' | 'card' | 'page' | 'driver' | 'other';
  /** What takes the most time where it matters. */ most: CostId | DeedId;
}
const RATES = [60, 72, 75, 90, 100, 120, 144, 165, 180, 240], refresh = (ms: number): number => RATES.find(r => Math.abs(1000 / ms / r - 1) < 0.06) ?? (ms > 15 || !ms ? 60 : Math.round(1000 / ms));

export function judge(taken: Readonly<Record<StageId, Taken>>): Report {
  const F = Object.fromEntries(PLAN.map(s => [s.id, reduce(taken[s.id])])) as Record<StageId, Found>;
  // some clocks of cards count the time in which nothing happens, or only a part of the work: then the rows know better
  const clock = PLAN.every(s => s.id === 'still' || F[s.id].clock !== null) && Math.abs(Math.log(F.all.clock! / F.all.card)) < 0.4, card = (f: Found): number => (clock ? f.clock ?? 0 : f.card), tell = (f: Found) => f.tell;
  // a page that hands over a picture may have to wait until the card has taken it. Where nothing is drawn nobody waits, so only there one sees what the interface really costs
  const page = (f: Found) => f.ride + f.figures + f.tell + (f === F.bare ? 0 : F.still.words), both = (f: Found): Both => ({ card: card(f), page: page(f) });
  const at = new Map(PLAN.map((s, i) => [s.id, i / (PLAN.length - 1)])), less = (id: StageId, of: (f: Found) => number): number => { const k = at.get(id)!; return of(F.all) * (1 - k) + of(F.again) * k - of(F[id]); }, mean = (of: (f: Found) => number) => (of(F.all) + of(F.again)) / 2, apart = ['ground', 'shadows', 'things', 'grass', 'riders'] as const;
  const costs = Object.fromEntries([...apart, 'leaves' as const].map(id => [id, { card: less(id, card), page: less(id, tell) }])) as Record<CostId, Both>, rest = (all: number, of: 'card' | 'page') => all - costs.empty[of] - sum(apart.map(id => costs[id][of]));
  costs.empty = { card: card(F.empty), page: F.empty.tell - F.still.tell }; costs.rest = { card: rest(mean(card), 'card'), page: rest(mean(tell) - F.still.tell, 'page') };
  const deeds: Record<DeedId, number> = { ride: mean(f => f.ride), figures: mean(f => f.figures), choose: F.still.tell, tell: mean(tell) - F.still.tell, words: F.still.words };
  const first = both(F.all), last = both(F.again), { rate, pace } = F.all, hz = refresh(Math.min(...PLAN.map(s => F[s.id].gap || Infinity))), shown = 1000 / hz, work = Math.max(first.card, first.page), took = 1000 / (rate || hz);
  // a picture that misses a refresh by a little waits for the next one
  const meant = Math.ceil(work / shown - 0.05) * shown * 1.25, holds = rate > hz * 0.95 ? 'screen' : pace > work * 1.15 + 0.5 ? 'driver' : took > meant ? 'other' : first.card >= first.page ? 'card' : 'page';
  const largest = <K extends string>(ids: readonly K[], of: (k: K) => number): K => ids.reduce((a, b) => (of(b) > of(a) ? b : a)), byCard = holds === 'card' || (holds !== 'page' && first.card >= first.page);
  // nobody can look in between, but one sees without which part the ride is really faster; two that both reach what the screen can show differ in what they cost
  const gain = largest(apart, c => F[c].rate + 0.02 * (costs[c].card + costs[c].page));
  return { rate, hz, could: 1000 / Math.max(work, pace), late: F.all.late, longest: F.all.longest, first, last, half: both(F.half), costs, deeds, rates: Object.fromEntries(PLAN.map(s => [s.id, F[s.id].rate])) as Record<StageId, number>, clock, pace, holds,
    most: holds === 'driver' ? (F[gain].rate > rate * 1.05 ? gain : 'tell') : byCard ? largest([...apart, 'empty'] as const, c => costs[c].card) : largest(DEEDS, d => deeds[d]) };
}

/* ---------- the best picture for this phone ---------- */

/** What a picture costs at each step of the light way against the one that was measured: the part that has nothing to do with the number of pixels, and the work of the page. A rough scale, from the triangles and calls
 *  that tools/cost.mjs counts on this road (0.83, 1, 1.16, 1.44 and 0.90, 1, 1.02, 1.13) and a little more, because the corners of the land, now the same at every step, are to become fewer. The controller goes on from there. */
const CORNERS = [0.8, 1, 1.2, 1.5], THOUGHTS = [0.9, 1, 1.1, 1.25];
/** Share of a refresh that the work may fill; the slowest even pace; how much coarser than possible a picture may be (each side) before a slower pace is the better choice; and what a step more of detail is worth against that. */
const AIR = 0.85, SLOWEST = 28, COARSE = 0.6, DETAIL = 0.04;
export interface Place { /** Pixels of a whole picture on this screen, for each step. */ pixels: readonly number[]; /** The smallest share of each side, and the highest step that this phone has the memory for. */ least: number; top: number; /** Pictures a second that the player aims for. */ aim: number }
export interface Choice { step: number; scale: number; /** So many pixels are drawn then. */ pixels: number; /** The pace for which it is made; 0: it is the least there is, and still too slow. */ rate: number }

/** The finest picture that this phone can draw at an even pace. Rather thirty good ones a second than forty that come and go and are too coarse as well. */
export function choose(r: Report, { pixels, least, top, aim }: Place): Choice {
  // after a while a phone is as slow as it was at the end of the test
  const all = Math.max(r.first.card, r.last.card), page = Math.max(r.first.page, r.last.page), share = r.first.card > 0 ? clamp(2 * (r.first.card - r.half.card) / r.first.card, 0, 1) : 0, wide = all * share, corners = all - wide, most = pixels[top], pick = (step: number, scale: number, rate: number): Choice => ({ step, scale, pixels: Math.round(scale * scale * pixels[step]), rate });
  // what the driver needs is there at every number of pixels, and so are the corners that many chips of phones work off before all pixels
  const driver = r.holds === 'driver' ? r.pace : 0; let best = pick(0, least, 0);
  for (let n = Math.max(1, Math.floor(r.hz / aim + 0.06)); r.hz / n >= SLOWEST; n++) {
    const rate = r.hz / n, room = 1000 / rate * AIR; let good = 0;
    for (let step = top; step >= 0; step--) {
      const left = room - corners * CORNERS[step], scale = Math.floor(100 * Math.min(1, wide > 0 ? Math.sqrt(Math.max(0, left / wide) * pixels[STEP] / pixels[step]) : left > 0 ? 1 : 0)) / 100; if (Math.max(page * THOUGHTS[step], driver * CORNERS[step]) > room || scale < least) continue;
      const worth = Math.min(0.9, scale * Math.sqrt(pixels[step] / most)) + step * DETAIL; if (worth > good) { good = worth; best = pick(step, scale, rate); }
    }
    if (good && Math.sqrt(best.pixels / most) >= COARSE) break;
  }
  return best;
}
/** Pixels of the whole picture on a screen of so many: every step has its own limit (engine.ts, resize). */
export const roomOn = (screen: number): number[] => STEPS.map(s => Math.min(screen, s.maxPixels));

/* ---------- in words ---------- */

const TAKES: Record<CostId | DeedId, string> = {
  ground: 'The ground takes', shadows: 'Shadows take', things: 'Trees and houses take', leaves: 'Leaves take', grass: 'Grass takes', riders: 'Riders and cars take', rest: 'Everything else takes', empty: 'Sky and glow take',
  ride: 'The ride itself takes', figures: 'Moving riders and cars takes', choose: 'Choosing what can be seen takes', tell: 'Telling the graphics chip what to draw takes', words: 'Words and numbers over the picture take',
};
/** For whoever holds the phone: one number, and a few sentences. */
export function words(r: Report, c: Choice | null, phone: boolean): { title: string; lines: string[] } {
  const it = phone ? 'phone' : 'device', n = Math.round(r.rate), could = Math.round(r.could), most = `${TAKES[r.most]} the most time.`;
  return { title: n ? `${n} picture${n === 1 ? '' : 's'} a second` : 'Less than one picture a second', lines: [
    r.holds === 'screen' ? `That is all that the screen of your ${it} can show.${could > r.hz * 1.15 ? ` There would be time for ${could}.` : ''} ${most}`
      : r.holds === 'other' ? `Your ${it} has time for more, but something holds the pictures back. Often that is a battery saver, or the ${it} is hot.`
      : `The screen of your ${it} could show ${r.hz}. ${r.holds === 'card' ? 'It is the graphics chip that needs longer.' : r.holds === 'page' ? 'It is the processor that needs longer, not the graphics chip.' : 'It is the work between the processor and the graphics chip that takes longer.'} ${most}`,
    ...(c ? [c.rate ? `The picture is set to that now: detail ${c.step + 1} of ${STEPS.length}, ${Math.round(c.scale * 100)} % of the width and height, for an even ${Math.round(c.rate)}.` : 'Even the simplest picture takes too long here. That is the one that is set now.'] : []),
  ] };
}

export interface Facts {
  version: string; chip: string; /** WebGL 2 or WebGPU, and what of its extras is there and what is not. */ way: string; has: readonly string[]; lacks: readonly string[]; system: string; cores: number; /** GB */ memory: number;
  /** Pixels of the whole screen, and of the picture as it was measured. */ screen: readonly [number, number]; drawn: readonly [number, number]; /** Name of the picture in the settings, and what the controller had made of it until then. */ quality: string; was: string;
}
const NAMES: Record<CostId, string> = { ground: 'ground and sea', shadows: 'shadows', things: 'trees and houses', leaves: '- leaves of that', grass: 'grass', riders: 'riders and cars', rest: 'rest and overlaps', empty: 'sky and passes' }, HELD = { screen: 'only the screen', card: 'the graphics chip', page: 'the processor', driver: 'the driver or by corners', other: 'something else' } as const;
/** Android's share sheet takes no more (App.java). */
export const LETTER = 2000;
/** For whoever works on the game: all that was measured, and nothing about the person. */
export function letter(r: Report, f: Facts, c: Choice | null): string {
  const n1 = (v: number) => v.toFixed(1).replace(/^-0\.0$/, '0.0'), two = (b: Both) => `${n1(b.card)} / ${n1(b.page)}`, some = (a: readonly string[]) => a.join(', ');
  return [
    `Duskline ${f.version}, speed test`, f.chip.replace(/-\w+\.[\da-f]{16,}/, ''), `${f.way}${f.has.length ? ` with ${some(f.has)}` : ''}${f.lacks.length ? `, without ${some(f.lacks)}` : ''}`,
    some([f.system, ...(f.cores ? [`${f.cores} cores`] : []), ...(f.memory ? [`${f.memory} GB`] : [])]), `Screen ${f.screen.join(' x ')}, ${r.hz} a second. Drawn ${f.drawn.join(' x ')}, picture ${f.quality}${c ? `, detail ${STEP + 1} of ${STEPS.length}` : ''}`, '',
    `${n1(r.rate)} pictures a second, ${Math.round(r.late * 100)} % late, longest wait ${Math.round(r.longest)} ms. Held back by ${HELD[r.holds]}.`, '',
    'ms for a picture, graphics chip / processor', `everything ${two(r.first)}, at the end ${two(r.last)}`, `half of the pixels ${two(r.half)}`, ...COSTS.map(k => `${NAMES[k]} ${two(r.costs[k])}`),
    `processor: ride ${n1(r.deeds.ride)}, figures ${n1(r.deeds.figures)}, choosing ${n1(r.deeds.choose)}, telling the chip ${n1(r.deeds.tell)}, interface ${n1(r.deeds.words)}`, `(chip by ${r.clock ? 'its own clock' : 'fences'}, slowest of all with driver and corners ${n1(r.pace)}; processor for the parts: only telling the chip)`, '',
    `Pictures a second without: ${PLAN.filter(s => s.out.size && s.id !== 'empty' && s.id !== 'still').map(s => `${s.id} ${Math.round(r.rates[s.id])}`).join(', ')}, interface ${Math.round(r.rates.bare)}; half of the pixels ${Math.round(r.rates.half)}, only sky ${Math.round(r.rates.empty)}, nothing drawn ${Math.round(r.rates.still)}`,
    ...(c ? [`Set to detail ${c.step + 1} of ${STEPS.length}, ${Math.round(c.scale * 100)} %, ${(c.pixels / 1e6).toFixed(2)} million pixels, ${c.rate ? `${Math.round(c.rate)} a second` : 'and too slow all the same'}${f.was ? `. It was ${f.was}` : ''}`] : []),
  ].join('\n').slice(0, LETTER);
}

/** What newer browsers say when they are asked, because they hide the version of Android in the old line ("Android 10; K"). */
export interface Hints { platform?: string; platformVersion?: string }
/** "Android 14, web view 131.0.6778.135", out of what a browser says about itself. */
export function systemOf(agent: string, hints: Hints = {}): string {
  const short = (v: string) => v.replace(/_/g, '.').replace(/(\.0)+$/, ''), old = /Android ([\d.]+)/.exec(agent)?.[1], apple = /(?:iPhone|CPU) OS ([\d_]+)/.exec(agent)?.[1];
  const system = old || hints.platform === 'Android' ? `Android ${short(hints.platformVersion || old || '')}`.trim() : apple ? `iOS ${short(apple)}` : /Windows/.test(agent) ? 'Windows' : /Mac OS X/.test(agent) ? 'macOS' : /Linux|X11/.test(agent) ? 'Linux' : 'another system';
  const by = ([[/Edg(?:A|iOS)?\/([\d.]+)/, 'Edge'], [/SamsungBrowser\/([\d.]+)/, 'Samsung Internet'], [/Firefox\/([\d.]+)/, 'Firefox'], [/(?:Chrome|CriOS)\/([\d.]+)/, /; wv\)/.test(agent) ? 'web view' : 'Chrome'], [/Version\/([\d.]+).*Safari/, 'Safari']] as const).map(([re, name]) => { const v = re.exec(agent)?.[1]; return v && `${name} ${short(v)}`; }).find(Boolean);
  return by ? `${system}, ${by}` : system;
}
