/** What lies on the road and what comes down on it: crates and the mothership's marked spots. Both follow from the seed (and the clock) alone. */
import type { CrateKind, StrikeView } from './types.ts';
import { clamp, clamp01, hash, lerp, random, smooth } from './math.ts';
import type { Road } from './track.ts';

export interface Crate { id: number; place: number; kind: CrateKind; s: number; d: number }

/** A place every 260 to 340 m, one to three crates side by side in the right lane. Of three spots the straightest is taken: nobody should have to choose in a hairpin. */
export function placeCrates(track: Road, seed: number, kinds: readonly CrateKind[]): Crate[] {
  const out: Crate[] = [], rnd = random(seed ^ 0xc7a7e5); if (!kinds.length) return out;
  let s = track.start - 130;
  for (let place = 0; ; place++) {
    let best = 0, bend = Infinity;
    for (let i = 0; i < 3; i++) { const q = s + 260 + 80 * rnd(); let k = 0; for (let j = -2; j <= 2; j++) k += Math.abs(track.kappaAt(q + j * 8)); if (k < bend) { bend = k; best = q; } }
    s = best; if (s > track.finish - 120) return out;
    const n = 1 + Math.floor(rnd() * 3), wide = track.halfWidth(s, 1), first = Math.floor(rnd() * kinds.length), middle = n === 1 ? lerp(1.2, wide - 1.3, rnd()) : (0.75 + wide - 0.85) / 2;
    // the first place always has what the fight is about; side by side never lies twice the same if there is a choice
    for (let i = 0; i < n; i++) out.push({ id: place * 3 + i, place, kind: kinds[place ? (first + i) % kinds.length : i % kinds.length], s, d: middle + (i - (n - 1) / 2) * (n === 3 ? 1.12 : 1.4) });
  }
}

/** The mothership hangs over two stretches of the road, as shares of the way. */
const OVER = [[0.27, 0.38], [0.66, 0.77]] as const;
const EVERY = 17, PERIOD = 2900, WARN = 1100, BURN = 500;      // metres between spots; ms from one burst of a spot to the next, warning, fire
export const SPOT = 1.6;                                       // radius of a burnt spot, m
export interface Spot { s: number; d: number; warn: number; fire: number }

export function createShip(track: Road, seed: number) {
  const span = track.finish - track.start, over = OVER.map(([a, b]) => ({ s0: track.start + span * a, s1: track.start + span * b }));
  /** Spot j at race clock ms, or false while it is quiet. */
  function spot(j: number, ms: number, o: Spot): boolean {
    const t = ms + PERIOD * hash(j, seed + 41), turn = Math.floor(t / PERIOD), u = t - turn * PERIOD;
    if (u > WARN + BURN || ms - u < 0) return false;
    const s = j * EVERY + (hash(j + turn * 7919, seed + 43) - 0.5) * 6;
    o.s = s; o.d = lerp(-track.halfWidth(s, -1) + 1.5, track.halfWidth(s, 1) - 0.9, hash(j + turn * 7919, seed + 47)); o.warn = Math.min(1, u / WARN); o.fire = clamp01((u - WARN) / BURN);
    return true;
  }
  return {
    over,
    /** Calls back for every spot that is marked or burns between s0 and s1. */
    spots(ms: number, s0: number, s1: number, fn: (o: Spot, j: number) => void): void {
      const o: Spot = { s: 0, d: 0, warn: 0, fire: 0 };
      for (const z of over) for (let j = Math.ceil(Math.max(z.s0, s0) / EVERY); j * EVERY <= Math.min(z.s1, s1); j++) if (spot(j, ms, o)) fn(o, j);
    },
    /** Where it hangs for somebody at s: ahead of him over its stretch, coming down out of the sky before and rising after. Null when it is not about. */
    above(s: number): { s: number; up: number } | null {
      for (const z of over) if (s > z.s0 - 170 && s < z.s1 + 90) return { s: clamp(s + 40, z.s0 + 20, z.s1 - 20), up: 34 + 130 * (1 - smooth(z.s0 - 170, z.s0 - 40, s)) + 130 * smooth(z.s1 + 10, z.s1 + 90, s) };
      return null;
    },
  };
}
export const strikeOf = (track: Road, o: Spot, out: StrikeView): StrikeView => {
  const p = track.at(o.s), l = 1 / Math.hypot(p.tx, p.tz);
  out.x = p.x - p.tz * l * o.d; out.y = track.surfaceY(o.s, o.d); out.z = p.z + p.tx * l * o.d; out.r = SPOT; out.warn = o.warn; out.fire = o.fire; return out;
};
