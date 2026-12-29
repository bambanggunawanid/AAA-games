/** What hits do to a rival. Its run is known in advance; a hit only holds back its own clock for a while. Everything here follows from the list
 *  of hits alone, so all clients that know the same list see the same ride, in whatever order the reports came in. */
import type { Knock } from '../net/types.ts';
import { hash, smooth, TAU } from './math.ts';

/** How a rival's clock runs after a hit: down to `floor` within `down` seconds, stays there, and comes back. */
interface Hold { down: number; stay: number; up: number; floor: number }
/** Spinning to a stand still: 2.6 s are lost. */
const SPIN: Hold = { down: 0.5, stay: 1.6, up: 1.5, floor: 0 };
/** An elbow, a tremor or somebody's gravity: 0.8 s are lost, nobody stops. */
const STUMBLE: Hold = { down: 0.3, stay: 0.6, up: 0.9, floor: 0.35 };
/** ms after a hit in which no other counts, unless it is a real one after a stumble. */
export const SPARED = 1500;
const TUMBLE = 1.2;                                            // s until one that is out disappears

export interface Hit { t: number; hits: number; hp: number; out: boolean }              // hp = what is left after it
export interface Fate {
  /** Those that counted, oldest first. */
  readonly hits: readonly Hit[];
  readonly goneAt: number;                                     // race clock in ms, Infinity while it rides
  /** The rival's own clock at race clock ms, and how fast it runs (1 = as planned). */
  own(ms: number): number; pace(ms: number): number;
  /** Race clock at which its own clock reads `own`; Infinity if it never does. */
  when(own: number): number;
  hp(ms: number): number;
  /** Reeling from a hit: 1 right after it .. 0, turned by `spin` rad, `up` metres in the air, `heavy` = cannot be hit again yet. */
  reel(ms: number, out: Reel): Reel;
}
export interface Reel { heavy: boolean; light: boolean; spin: number; sway: number; up: number; hidden: boolean }
export const newReel = (): Reel => ({ heavy: false, light: false, spin: 0, sway: 0, up: 0, hidden: false });

interface Piece extends Hit { h: Hold; from: number; low: number; own: number; turn: number }

const S = (x: number) => x * x * (3 - 2 * x), I = (x: number) => x * x * x - x * x * x * x / 2;             // smooth step and its integral
const paceIn = (p: Piece, u: number): number => {
  const { down, stay, up } = p.h;
  if (u < down) return p.from + (p.low - p.from) * S(u / down);
  if (p.out || u < down + stay) return p.low;
  return u < down + stay + up ? p.low + (1 - p.low) * S((u - down - stay) / up) : 1;
};
/** Seconds of own clock that passed u seconds after the hit. */
function ran(p: Piece, u: number): number {
  const { down, stay, up } = p.h, a = Math.min(1, u / down), slow = down * (p.from * a + (p.low - p.from) * I(a));
  if (u <= down) return slow;
  if (p.out || u <= down + stay) return slow + p.low * (u - down);
  const b = Math.min(1, (u - down - stay) / up);
  return slow + p.low * stay + up * (p.low * b + (1 - p.low) * I(b)) + Math.max(0, u - down - stay - up);
}

/** `knocks` in any order, `finish` = own clock at which it crosses the line, or whether it has crossed it by then, `lives` = hits it can take, 0 = any number. */
export function fateOf(knocks: readonly Knock[], bot: number, finish: number | ((own: number) => boolean), lives: number): Fate {
  const mine = knocks.filter(k => k.bot === bot && k.t >= 0).sort((a, b) => a.t - b.t || b.hits - a.hits), pieces: Piece[] = [];
  const at = (ms: number) => { let i = pieces.length - 1; while (i >= 0 && pieces[i].t > ms) i--; return pieces[i]; };
  const own = (ms: number) => { const p = at(ms); return p ? p.own + ran(p, (ms - p.t) / 1000) * 1000 : ms; };
  const pace = (ms: number) => { const p = at(ms); return p ? paceIn(p, (ms - p.t) / 1000) : 1; };
  let hp = lives, goneAt = Infinity; const over = typeof finish === 'number' ? (x: number) => x >= finish : finish;
  for (const k of mine) {
    const last = pieces[pieces.length - 1], now = own(k.t);
    if (goneAt < Infinity || over(now) || (last && k.t - last.t < SPARED && (last.hits > 0 || k.hits === 0))) continue;
    const h = k.hits > 0 ? SPIN : STUMBLE, from = pace(k.t); if (lives) hp = Math.max(0, hp - k.hits);
    const out = lives > 0 && hp === 0; if (out) goneAt = k.t;
    pieces.push({ t: k.t, hits: k.hits, hp, out, h, from, low: Math.min(from, h.floor), own: now, turn: hash(k.t, bot) < 0.5 ? -1 : 1 });
  }
  return {
    hits: pieces, goneAt, own, pace,
    when(x) {
      let i = pieces.length - 1; while (i >= 0 && pieces[i].own >= x) i--;
      const p = pieces[i]; if (!p) return x;
      if (p.out) return Infinity;
      let lo = p.t, hi = p.t + (x - p.own) + 5000;
      for (let n = 0; n < 40; n++) { const m = (lo + hi) / 2; if (p.own + ran(p, (m - p.t) / 1000) * 1000 < x) lo = m; else hi = m; }
      return hi;
    },
    hp: ms => at(ms)?.hp ?? lives,
    reel(ms, o) {
      const p = at(ms), u = p ? (ms - p.t) / 1000 : 99; o.heavy = o.light = o.hidden = false; o.spin = o.sway = o.up = 0;
      if (!p) return o;
      if (p.hits > 0) {
        o.heavy = p.out || u < SPIN.down + SPIN.stay * 0.8; o.spin = u < 1.3 ? p.turn * TAU * 2 * (1 - (1 - u / 1.3) ** 2) : 0;
        if (p.out) { o.hidden = u > TUMBLE; const v = Math.min(u, TUMBLE); o.up = 4.4 * v * (1 - v / TUMBLE); }
      } else if (u < 0.9) { o.light = true; o.sway = p.turn * 0.4 * Math.sin(u * 13) * (1 - smooth(0.4, 0.9, u)); }
      return o;
    },
  };
}
