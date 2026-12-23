/** Keeps the ride smooth: watches how long pictures take and says how many pixels of each side the card may draw. No clock and no graphics card in here, so tests can feed it made-up times.
 *
 *  A picture has a budget: the longest whole number of screen refreshes that still gives the wanted frames a second, less a little air. What counts is the middle one of the
 *  last times, so a single hitch, or three, never moves anything. When the middle leaves its band, one jump goes to where it belongs (cost grows with the pixels), not a crawl;
 *  going up needs more patience, and more still after a step up that had to be taken back. */
export type Mode = 'auto' | 'native' | 'quality' | 'balanced' | 'performance';
export const SHARE: Record<Exclude<Mode, 'auto'>, number> = { native: 1, quality: 0.67, balanced: 0.58, performance: 0.5 };
/** Different places inside a pixel before the pattern repeats: eight for each pixel of the finished picture. */
export const jitterSteps = (scale: number): number => Math.min(32, Math.max(16, Math.round(8 / (scale * scale))));

export interface Pacer {
  /** Share of each side that is drawn. */ readonly scale: number;
  /** Too slow even with as few pixels as allowed. */ readonly slow: boolean;
  /** Milliseconds a picture may take on the card, and what one screen refresh lasts. */ readonly budget: number; readonly refresh: number;
  range(least: number, most: number): void;
  tune(mode: Mode, smooth: number): void;
  /** The time between two refreshes of the screen, measured while there was little to draw. */
  screen(ms: number): void;
  /** One picture was drawn. `step`: time since the one before; `card`: a new measurement of the time on the card, 0 = none; `sure`: it comes from the card's own clock.
   *  Returns whether `scale` has changed. */
  frame(step: number, card: number, sure: boolean): boolean;
}

const RATES = [60, 72, 75, 90, 100, 120, 144, 165, 180, 240, 360], AIR = 0.88, FIXED = 0.3, GRID = 50;
const middle = (a: Float64Array, n: number, sorted: Float64Array, at = 0.5): number => { const s = sorted.subarray(0, n); s.set(a.subarray(0, n)); s.sort(); return s[Math.min(n - 1, Math.floor(n * at))]; };

export function createPacer(least = 0.5, most = 1): Pacer {
  const steps = new Float64Array(60), loads = new Float64Array(15), room = new Float64Array(60); let ns = 0, is = 0, nl = 0, il = 0;
  let mode: Mode = 'auto', smooth = 60, scale = most, refresh = 1000 / 60, budget = refresh * AIR, clock = 0, quiet = 0, calm = 0, late = 0, told = 0, wait = 2500, raised = -1e9, turned = -1e9, slow = false;
  const forget = () => { nl = il = 0; quiet = 6; calm = 0; told = clock; }, move = (to: number): boolean => { if (Math.abs(to - scale) < 1e-6) return false; scale = to; forget(); return true; };
  const aim = () => { const n = Math.max(1, Math.floor(1000 / smooth / refresh + 0.06)); budget = n * refresh * AIR; };
  const rate = (ms: number): number => { let best = 0, off = 0.07; for (const r of RATES) if (Math.abs(1000 / ms / r - 1) < off) { off = Math.abs(1000 / ms / r - 1); best = 1000 / r; } return best; };
  /** The screen shows what the fastest usual gaps say. Longer gaps are only believed when the card had time to spare, and never more than those of 60 a second. */
  const look = () => {
    if (ns < 30 || is % 15) return; const ms = middle(steps, ns, room, 0.2), best = ms > 16 ? 1000 / 60 : rate(ms); if (!best || Math.abs(best - refresh) < 0.1) return;
    if (best < refresh || (nl > 8 && middle(loads, nl, room) < refresh * 0.75)) { refresh = best; aim(); }
  };
  aim();
  return {
    get scale() { return scale; }, get slow() { return slow; }, get budget() { return budget; }, get refresh() { return refresh; },
    range(a, b) { least = a; most = b; scale = mode === 'auto' ? b : SHARE[mode]; slow = false; late = 0; wait = 2500; raised = -1e9; forget(); },
    tune(m, s) { if (s !== smooth) { smooth = s; aim(); wait = 2500; slow = false; late = 0; forget(); } if (m !== mode) { mode = m; slow = false; late = 0; wait = 2500; scale = m === 'auto' ? Math.min(most, Math.max(least, scale)) : SHARE[m]; forget(); } },
    screen(ms) { const r = rate(ms); if (r) { refresh = r; aim(); } },
    frame(step, card, sure) {
      if (!(step > 0) || step > 1000) { forget(); ns = is = 0; return false; }                        // the page was hidden
      clock += step; steps[is % steps.length] = step; is++; ns = Math.min(ns + 1, steps.length); look();
      if (quiet > 0) { quiet--; return false; }                                                        // what arrives now was still drawn with the old number of pixels
      if (card <= 0) return false; loads[il % loads.length] = card; il++; nl = Math.min(nl + 1, loads.length); if (nl < 9) return false; const since = clock - told; told = clock;
      let ms = middle(loads, nl, room);
      if (!sure) { // without the card's clock: time until the work was reported done, which hides queues, and the gaps between pictures, which hide the headroom
        const gap = ns > 12 ? middle(steps, ns, room) : refresh, want = budget / AIR;
        if (gap > want * 1.3) { if (ms < budget * 0.6) { late = 0; calm = 0; return false; } ms = ms > budget ? Math.min(ms, gap) : gap; }           // long gaps with little work: the browser holds the pictures back
      }
      if (ms > budget * 1.04) late += since; else late = Math.max(0, late - since * 2); slow = late > 2500 && (mode !== 'auto' || scale <= least + 0.005); if (mode !== 'auto') return false;
      const fit = (goal: number, by: (x: number) => number) => { const pixels = (goal - FIXED * ms) / ((1 - FIXED) * ms), to = scale * Math.sqrt(Math.max(0.3, pixels)); return Math.min(most, Math.max(least, by(to * GRID) / GRID)); };
      if (ms > budget) {
        calm = 0; const to = fit(budget * 0.87, Math.floor); if (to >= scale) return false; if (clock - raised < 45000) { wait = Math.min(60000, wait * 3); turned = clock; } raised = -1e9; return move(to);
      }
      if (ms > budget * 0.74 || scale >= most) { calm = 0; if (clock - turned > 120000) wait = 2500; return false; }
      calm += since; if (calm < wait) return false; const to = Math.min(fit(budget * 0.84, Math.floor), Math.floor((scale + 0.16) * GRID) / GRID, most); if (to < scale + 0.03 && to < most) { calm = 0; return false; } raised = clock; return move(to);
    },
  };
}
