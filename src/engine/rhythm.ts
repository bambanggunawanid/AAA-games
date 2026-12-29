/** The pace of the light way: how often a picture is drawn, out of how many pixels, and how rich the land is. No clock and no graphics card in here, so tests can feed it made-up phones.
 *
 *  The eye takes for smooth what is even, not what is many: every picture has to stay for the same number of refreshes of the screen. So there are only a few rates (60, 45 or 40, 30), and for each of
 *  them as many pixels as fill three quarters of the time there is. Who works at the limit stumbles over the next forest, and is hot and slow after five minutes.
 *  The first rate with a picture worth looking at wins: an even 30 with a good picture is better than 38 to 55 with a poor one.
 *
 *  Phones hide how fast they are: their clocks go down when there is little to do, and only some of them tell how long the card needs. But whoever has too much to do shows it, in the gaps between his
 *  pictures. So in the dark after a cut a look is taken: for a third of a second more is drawn than there may be time for, and one jump goes from there to the right place. Afterwards little changes:
 *  down at once when pictures come late, up only after a long calm. Fewer pixels help a card that is slow and not a processor that is: which of the two it is shows in what the last step has brought. */
export interface Found { /** Pictures a second. */ fps: number; /** Drawn pixels in millions, before they are brought up to the size of the screen. */ pixels: number; /** Of STEPS in quality.ts. */ step: number; /** What a picture costs beside its pixels, as `rest` below. */ rest?: number }
export interface Rhythm {
  /** Refreshes of the screen that each picture stays. */ readonly every: number; readonly pixels: number; readonly step: number; /** Milliseconds between two refreshes. */ readonly refresh: number;
  /** Too slow even with the fewest pixels at the lowest rate. */ readonly slow: boolean; /** The first look is over. */ readonly known: boolean; /** One is being taken. */ readonly looking: boolean; /** What to begin with next time. */ readonly found: Found;
  /** The screen refreshes, `t` in ms: is it time for the next picture? Whoever never asks draws whenever he likes, and nothing changes. */
  due(t: number): boolean;
  /** That picture was drawn. `page`: ms it kept the page busy, with everything else that was done since the one before; `card`: a new measurement of the card's time, 0 = none; `sure`: by the card's own clock and not only from when it was done. */
  drew(page: number, card: number, sure: boolean): void;
  /** Nothing in this picture was in the one before. `dark`: and nobody sees it yet. Only here the land gets richer or poorer, unless it is urgent. */
  cut(dark: boolean): void;
  /** The most pixels at each step, the fewest there may be, and those that are worth looking at; all in millions. `now`: how many to draw from now on, when the canvas has grown again. */ limits(most: readonly number[], least: number, good: number, now?: number): void;
  /** A screen with 60 refreshes a second knows nothing between 60 and 30. How many it would need for a rate between them that this phone can keep; 0 when that is of no use. */ readonly faster: 0 | 90 | 120;
  /** The speed test knows better: from now on like this. */ take(f: Found): void;
  /** Pictures a second that the player wants. */ aim(fps: number): void;
  /** The time between two refreshes, measured while there was little to do. */ screen(ms: number): void;
}

const RATES = [60, 72, 75, 90, 100, 120, 144, 165, 180, 240].map(r => 1000 / r), AIM = 0.75, KEEP = 60;
/** The last sixty of something. */
function memory() {
  const v = new Float64Array(KEEP), room = new Float64Array(KEEP); let n = 0;
  return {
    get n() { return Math.min(n, KEEP); }, push(x: number) { v[n++ % KEEP] = x; }, clear() { n = 0; }, /** Counted from the newest one. */ at: (i: number) => v[(n - 1 - i) % KEEP],
    /** Of the newest `m`: what the share `k` of them stays below. */ low(m: number, k = 0.5): number { m = Math.min(m, n, KEEP); if (!m) return 0; for (let i = 0; i < m; i++) room[i] = v[(n - 1 - i) % KEEP]; const s = room.subarray(0, m).sort(); return s[Math.min(m - 1, Math.floor(m * k))]; },
  };
}

/** `start`: what was found last time, or only the step to begin with. */
export function createRhythm(from: Found | number | null = null): Rhythm {
  const start = typeof from === 'object' ? from : null; let most: readonly number[] = [0.85, 1.15, 1.6, 2.3], least = 0.3, good = 0.55, smooth = 60, refresh = RATES[0];
  let step = start?.step ?? (typeof from === 'number' ? from : 1), pixels = start?.pixels ?? 1.15, every = 1, first = 1, last = 2;
  /** The time for a picture grows like `rest` + pixels: what does not depend on them, in millions of them. Large when the processor is what is slow. */ let rest = start?.rest ?? 0.5;
  let now = 0, tick = -1e9, drawn = 0, ticked = 0, away = 0, asked = false, quiet = 3, known = !!start, slow = false;
  /** Gaps between pictures; whether the page itself was too busy for the one before; what the page and the card needed. */
  const ticks = memory(), gaps = memory(), own = memory(), pages = memory(), cards = memory(); let sure = false, busy = 0;
  /** The look that is being taken, and what there was before it. */ let look: { from: number; every: number; pixels: number; step: number } | null = null, looked = -1e9;
  /** What the card needed for how many pixels a moment ago. */ let seen: { p: number; T: number; at: number } | null = null;
  /** After a stumble: no more than this for some minutes, and no faster rate. */ const roof = { every: 0, pixels: 0, until: -1e9 };
  /** The last fall to a slower rate and how long a picture stayed before it, with what `rest`; and how long the next one is to last. Anybody stumbles once: only who falls again and again stays down for long. */ const fell = { at: -1e9, ms: 0, rest: 0 }; let again = 30000;
  let calm = 0, wait = 20000, rose = -1e9, poor = 0, worst = 99, worstUntil = 0;

  const cap = () => most[step] ?? most[most.length - 1], span = (n: number) => n * refresh, goal = (n: number) => (1000 / span(n) > smooth * 1.2 ? 0.62 : AIM) * span(n);
  const forget = () => { gaps.clear(); own.clear(); pages.clear(); cards.clear(); quiet = 3; }, move = (n: number, p: number) => { every = n; pixels = Math.min(cap(), Math.max(least, p)); calm = now; forget(); };
  /** Which rates there are: from the slowest one that is as fast as wanted down to thirty. */
  function rates(ms: number): void { const was = span(every); roof.every = Math.ceil(roof.every * refresh / ms - 0.2); refresh = ms; first = Math.max(1, Math.floor(1000 / smooth / ms + 0.06)); last = Math.max(first, Math.floor(33.9 / ms + 0.06)); every = Math.min(last, Math.max(first, Math.ceil(was / ms - 0.2))); if (look) look.every = Math.min(last, Math.max(first, Math.ceil(look.every * was / span(every) - 0.2))); }
  /** The screen shows what the shortest usual gaps say. A gap that is no multiple of one sixtieth, and always the same, is a slow screen; a longer one may as well be a page that is late. */
  function screen(): void {
    if (ticks.n < 30 || ++ticked % 20) return; const ms = ticks.low(KEEP, 0.15), same = Math.abs(ticks.low(KEEP, 0.9) / ms - 1) < 0.06 && ms > 17.6 && ms < 30, r = same ? ms : ms > 17.6 ? RATES[0] : RATES.find(x => Math.abs(x / ms - 1) < 0.06) ?? refresh;
    if (Math.abs(r / refresh - 1) > 0.02) {
      // a screen that goes slower by itself looks at first like pictures that are late: that fall was none
      const none = r > refresh && now - fell.at < 3000; rates(r); if (none) { every = Math.min(last, Math.max(first, Math.ceil(fell.ms / r - 0.2))); rest = fell.rest; seen = null; roof.until = fell.at = -1e9; again = 30000; }
      forget(); looked = -1e9;
    }                       // other rates than before: the next cut shows whether one of them is better
  }

  const lateBy = (i: number) => gaps.at(i) > span(every) + refresh * 0.5, late = (m: number) => { let k = 0; m = Math.min(m, gaps.n); for (let i = 0; i < m; i++) if (lateBy(i) && !own.at(i)) k++; return k; };
  /** What a picture takes when there is too much to do: the mean of the newest gaps. A few that are far longer than the others, and those the page itself has made, are something else. */
  function needs(m: number): number { const top = gaps.low(m, 0.5) * 2.6 + 1; let sum = 0, k = 0, all = 0; m = Math.min(m, gaps.n); for (let i = 0; i < m; i++) { const g = gaps.at(i); all += g; if (g < top && !own.at(i)) { sum += g; k++; } } return k > 3 ? sum / k : all / m; }
  /** Two times for two numbers of pixels, shortly after each other, tell what the pixels cost. */
  function learn(T: number): void {
    const p = pixels, was = seen; seen = { p, T, at: now }; const c = cards.n > 2 ? cards.low(KEEP, sure ? 0.5 : 0.25) : T; if (c < T * 0.5) { rest = 20; return; }                    // the card is done long before the next picture comes
    if (!was || now - was.at > 8000 || Math.abs(Math.log(p / was.p)) < 0.13) return; const [a, b] = p > was.p ? [seen, was] : [was, seen], r = a.T <= b.T * 1.02 ? 20 : (b.T * a.p - a.T * b.p) / (a.T - b.T), k = Math.min(20, Math.max(0.1, r)); rest = k > 8 ? 20 : rest > 8 ? k : rest + (k - rest) * 0.7;
  }
  /** What was needed last, and for how many pixels. */ const newest = { T: 0, p: 0 };
  /** Where a phone belongs that needs T ms for the pixels it draws now. `from`: the rate it had; a faster one has to be worth it. */
  function place(T: number, from: number): { n: number; p: number; ok: boolean } {
    newest.T = T; newest.p = pixels; const page = pages.low(30, 0.6), tied = now < roof.until; let p = 0;
    for (let n = first; n <= last; n++) {
      p = goal(n) * (rest + pixels) / T - rest; if (tied && n < roof.every) continue; if (tied && n === roof.every) p = Math.min(p, roof.pixels);
      if (page < 0.85 * span(n) && p >= good * (n < from ? 1.3 : 1) * (1000 / span(n) > smooth * 1.2 ? 1.3 : 1)) return { n, p: Math.min(cap(), p), ok: true };
    }
    return rest > 8 ? { n: last, p: Math.max(pixels, good), ok: T < 1.03 * span(last) } : { n: last, p: Math.min(cap(), Math.max(least, p)), ok: p > least };          // fewer pixels are of no use to a slow processor
  }

  /** The look is over once there are enough pictures that are not the first ones of their kind. */
  function finish(): void {
    const l = look!, n = gaps.n, age = now - l.from; if (n < 3 || (n < 5 && gaps.low(n, 0.3) < 700) || (age < 330 && n < 20) || (age < 1500 && n < 12 && gaps.low(n, 0.8) > 2.6 * gaps.low(n, 0.3))) return;
    const B = span(every), over = late(n) >= n * 0.15; let T = over ? needs(n) : Math.min(0.95 * B, cards.n > 2 ? cards.low(KEEP, sure ? 0.5 : 0.25) : B); if (over) learn(T);
    // a screen that is faster than anybody has asked for: if it can be had, take it, the next lower rate would be less than what was asked for
    else if (1000 / B > smooth * 1.2 && now > roof.until) T = Math.min(T, B * 0.6);
    const to = place(T, l.every), proven = known && now - calm > 20000; look = null; looked = now; slow = !to.ok; if (proven && step === l.step && to.n === l.every) to.p = Math.sqrt(to.p * l.pixels);
    // a richer land has to leave as many pixels as there were
    if (step > l.step && (to.n > l.every || to.p < Math.min(l.pixels, most[l.step]) * 0.95)) { worst = step; worstUntil = now + 600000; step = l.step; known = true; move(l.every, l.pixels); return; }
    if (known && step === l.step && to.n === l.every && Math.abs(to.p / l.pixels - 1) < 0.15) move(l.every, l.pixels); else move(to.n, to.p); known = true;
  }
  function judge(): void {
    if (look) return finish(); const before = rest, n = gaps.n, B = span(every), S = Math.min(n, 12), page = n >= 8 ? pages.low(30, 0.6) : 0; let T = 0;
    if (S >= 8 && late(S) >= S * 0.4) learn(T = Math.max(needs(S), B * 1.02)); else if (n >= 40 && late(KEEP) >= n * 0.08) learn(T = Math.max(needs(KEEP), B * 1.02));
    else if (n >= 20 && every < last && page > 0.85 * B) T = B * 0.95; else if (sure && cards.n >= 12 && cards.low(24) > 0.97 * B) learn(T = cards.low(24));
    if (T) {
      // up went wrong: next time after a longer calm
      if (now - rose < 12000) wait = Math.min(600000, wait * 3); rose = -1e9; const to = place(T, every); slow = !to.ok; if (to.n > every) { const ago = now - fell.at; again = ago < 180000 ? Math.min(600000, again * 5) : 30000; if (ago > 3000) { fell.ms = span(every); fell.rest = before; } fell.at = now; } roof.every = to.n; roof.pixels = Math.max(least, to.p) * 1.1; roof.until = now + (to.n > every ? again : 240000);
      if (slow && step > 0 && (poor += now - calm) > 4000) { poor = 0; worst = step; worstUntil = now + 600000; step--; move(to.n, Math.max(to.p, least)); return; }          // it cannot be ridden like this: the land gets poorer at once
      if (to.n === every && to.p > pixels * 0.97) { calm = now; forget(); return; } move(to.n, to.p); return;
    }
    if (n < 40) return; poor = 0; if (cards.n < 6 || now - calm < wait) return; slow = false;
    const c = Math.max(cards.low(KEEP, sure ? 0.5 : 0.25), 0.3 * B), to = place(c, every), up = to.n < every || (to.n === every && to.p > pixels * 1.4); if (!up) return;
    rose = now; move(to.n, to.n < every ? to.p : Math.min(to.p, pixels * 1.5));
  }

  if (start) every = Math.max(1, Math.ceil(1000 / start.fps / refresh - 0.2)); rates(refresh);
  return {
    get every() { return every; }, get pixels() { return Math.min(pixels, cap()); }, get step() { return step; }, get refresh() { return refresh; }, get slow() { return slow; }, get known() { return known; }, get looking() { return look !== null; },
    get found() { const f = look ?? { every, pixels, step }; return { fps: Math.round(1000 / span(f.every)), pixels: Math.round(f.pixels * 1000) / 1000, step: f.step, rest: Math.round(rest * 100) / 100 }; },
    get faster() {
      if (!known || look || !newest.T || every !== last || span(every) < 30 || refresh < 16 || smooth > 60 || smooth < 45) return 0; const fits = (ms: number) => AIM * ms * (rest + newest.p) / newest.T - rest >= good * 1.2 && pages.low(30, 0.6) < 0.8 * ms; return fits(1000 / 45) ? 90 : fits(25) ? 120 : 0;
    },
    limits(m, l, g, p) { most = m; least = l; good = g; if (p) { if (look) look.pixels = p; else pixels = p; } pixels = Math.min(cap(), Math.max(l, pixels)); },
    take(f) { look = null; step = Math.min(most.length - 1, f.step); if (f.rest) rest = f.rest; known = true; slow = false; looked = now; roof.until = -1e9; worst = 99; wait = 20000; move(Math.min(last, Math.max(first, Math.ceil(1000 / f.fps / refresh - 0.2))), f.pixels); },
    aim(fps) { if (fps === smooth) return; smooth = fps; every = Math.max(1, Math.round(1000 / fps / refresh)); roof.until = -1e9; rates(refresh); forget(); if (known) looked = -1e9; },
    screen(ms) { const r = RATES.find(x => Math.abs(x / ms - 1) < 0.07); if (r && r !== refresh) { rates(r); looked = -1e9; } },
    due(t) {
      const d = t - tick; tick = t; away = d > 1000 ? away + 1 : 0;
      if (away > 2 && d < 9000) { /* nobody hides a page once a second: it is that slow */ } else if (away || d <= 0) { drawn = now = t; calm = t; ticks.clear(); forget(); if (look) look.from = t; return asked = true; }                       // the page was hidden
      ticks.push(d); screen(); const gap = t - drawn; if (gap < span(every) - refresh * 0.4) return false;
      drawn = now = t; if (quiet > 0) quiet--; else { gaps.push(gap); own.push(busy > Math.max(0.9 * span(every), gap * 0.5) ? 1 : 0); } return asked = true;
    },
    drew(page, card, clock) { if (!asked) return; asked = false; busy = page; if (card > 0 && quiet < 2) { if (clock !== sure) { sure = clock; cards.clear(); } cards.push(card); } if (quiet > 0) return; pages.push(page); if (look || gaps.n % 4 === 0) judge(); },
    cut(dark) {
      if (look) { look.from = now; forget(); return; } if (!dark || (known && now - looked < 45000)) return;
      const full = every === first && pixels > 0.97 * cap(), was = { from: now, every, pixels, step };
      // poorer when even the fewest pixels are too many or hardly any are left, richer when all are drawn: whether there is time for that the look will show
      if (known && step > 0 && (slow || (every === last && rest < 8 && pixels < Math.min(0.4, good)))) { worst = step; worstUntil = now + 600000; step--; was.step = step; } else if (known && full && step < most.length - 1 && (step + 1 < worst || now > worstUntil)) step++; else if (known && full) return;
      look = was; every = known && now < roof.until ? Math.max(first, roof.every) : first; pixels = Math.min(cap(), known ? was.pixels * 1.6 : cap()); forget();
    },
  };
}
