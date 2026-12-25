/** Where somebody falls: ground, rails, firm things and cars, in the form in which src/game/body.ts asks for them.
 *  roadPlace() answers from the same track, land and obstacles that the rider rides on. Tests make smaller places of their own. */
import type { Surface } from '../audio/types.ts';
import type { Ground } from './types.ts';
import { TrackFlag } from './types.ts';
import type { Hazards, Solid } from './obstacles.ts';
import type { Traffic } from './traffic.ts';
import { lerp, smooth } from './math.ts';
import { PARAPET, SHOULDER, fenceAt, heightAt, newSample, type Road } from './track.ts';

/** A rail or a parapet, as seen from the spot that was looked at: straight enough there, with the bend of the road. */
export interface Fence {
  x: number; y: number; z: number;             // the foot of its face, right beside that spot
  tx: number; tz: number;                      // level unit vector down the road
  nx: number; nz: number;                      // level unit vector from the face toward the road
  bend: number;                                // 1/m, positive where the face curves toward the road
  rise: number;                                // metres it climbs per level metre along (tx, tz)
  from: number; to: number;                    // where along (tx, tz) it begins and ends, m from that spot; far away if the end is out of reach
  h: number; wide: number;                     // how high it is and how thick
  stuff: 'steel' | 'stone';
}
/** What the body asks. One place belongs to one body, because it remembers where on the road it looked last. */
export interface Place {
  /** Called once a step with the middle of the body. Everything below is answered for there. */
  look(x: number, z: number): void;
  /** Height of the ground. The body asks at the corners of a grid and keeps the answers, so this may take its time. */
  height(x: number, z: number): number;
  readonly surface: Surface;
  readonly fences: readonly Fence[];
  /** Firm and light things that may be within a metre of (x, z). */
  near(x: number, z: number): readonly Solid[];
  /** Cars by the race clock in ms, or null where there are none. */
  readonly traffic: Pick<Traffic, 'count' | 'where' | 'pose'> | null;
  /** Metres along the road and to its right, the way down the road, and how much free ground there is to the left and to the right before a rail or the end of the shoulder. */
  readonly s: number; readonly d: number; readonly tx: number; readonly tz: number; readonly left: number; readonly right: number;
}

/** Tops of the guard rail and of the parapet above the ground, and how deep they are with their posts. */
const RAIL_H = 0.8, RAIL_WIDE = 0.3, WALL_H = 1, WALL_WIDE = 0.36;
/** Rails farther off than this are nobody's business. The rails behind a bridge stand closer to the road than its parapet: over so many metres the line leads there, so that nobody slides into their ends. */
const NEAR = 3.2, FUNNEL = 3;
/** Half metres along the road within which the beginning or the end of a rail is looked for. */
const REACH = 7;

/** What a place asks about things: with the low stones, if whoever answers knows them. */
export type Things = Pick<Hazards, 'near'> & Partial<Pick<Hazards, 'under'>>;
/** `s`: where on the road to begin looking, for a road that comes past itself. */
export function roadPlace(track: Road, ground: Ground, hazards: Things, traffic: Place['traffic'], s = 0): Place & { s: number } {
  const road = newSample(), at = { s, d: 0 }, spot = { s, d: 0 }, pool: Fence[] = [0, 1].map(() => ({ x: 0, y: 0, z: 0, tx: 0, tz: 1, nx: 1, nz: 0, bend: 0, rise: 0, from: -99, to: 99, h: 0, wide: 0, stuff: 'steel' })), fences: Fence[] = [];
  const deck = track.data.bridge, onBridge = (s: number) => (track.flagsAt(s) & TrackFlag.Bridge) !== 0;
  /** Whether a rail or a parapet stands at s, on the left (0) or the right (1). */
  const guarded = (s: number, k: number) => (track.flagsAt(s) & (TrackFlag.Bridge | (k ? TrackFlag.RailRight : TrackFlag.RailLeft))) !== 0, before = [0, 1].map(k => guarded(deck.s0 - 2, k)), after = [0, 1].map(k => guarded(deck.s1 + 2, k));
  /** Where between a, which is guarded, and b, which is not, it ends. */
  const edge = (a: number, b: number, k: number): number => { for (let n = 0; n < 7; n++) { const m = (a + b) / 2; if (guarded(m, k)) a = m; else b = m; } return a; };
  /** Metres beyond the asphalt at which its face stands. */
  const lineAt = (s: number, k: number): number => {
    const w = fenceAt(track, s, onBridge(s)); if (!onBridge(s)) return w; const near = Math.min(before[k] ? s - deck.s0 : 99, after[k] ? deck.s1 - s : 99); return near < FUNNEL ? lerp(fenceAt(track, deck.s1, false), w, smooth(0, FUNNEL, near)) : w;
  };
  const o = {
    s, d: 0, tx: 0, tz: 1, left: 9, right: 9, surface: 'asphalt' as Surface, fences, traffic, near: (x: number, z: number) => (hazards.under ? hazards.under(x, z) : hazards.near(x, z)),
    height(x: number, z: number) { track.projectTo(x, z, at.s, spot); return heightAt(track, ground, x, z, spot.s, spot.d, (track.flagsAt(spot.s) & TrackFlag.Bridge) !== 0); },
    look(x: number, z: number) {
      track.projectTo(x, z, o.s, at); track.at(at.s, road); o.s = at.s; o.d = at.d;
      const l = 1 / Math.hypot(road.tx, road.tz), tx = road.tx * l, tz = road.tz * l, bridge = (road.flags & TrackFlag.Bridge) !== 0, over = Math.abs(at.d) - (at.d < 0 ? road.hwl : road.hwr);
      o.tx = tx; o.tz = tz; o.surface = bridge && over <= PARAPET + 0.5 ? 'concrete' : over <= 0 ? 'asphalt' : over <= SHOULDER && !bridge ? 'gravel' : 'grass'; fences.length = 0;
      for (let k = 0; k < 2; k++) {
        const out = k ? 1 : -1, hw = k ? road.hwr : road.hwl, rail = guarded(at.s, k); let c = at.s; if (!rail) for (let j = 1; j <= REACH && c === at.s; j++) if (guarded(at.s + j / 2, k)) c += j / 2; else if (guarded(at.s - j / 2, k)) c -= j / 2;
        const line = (hw + (rail || c !== at.s ? lineAt(c, k) : SHOULDER)) * out, free = (line - at.d) * out, beyond = (hw + SHOULDER) - at.d * out; if (k) o.right = rail ? free : beyond; else o.left = rail ? free : beyond;
        if (!rail && c === at.s || Math.abs(free) > NEAR) continue;
        // where it begins and ends, as far as he can get there soon
        let a = 0, b = 0; while (a < REACH && guarded(c - (a + 1) / 2, k)) a++; while (b < REACH && guarded(c + (b + 1) / 2, k)) b++; const wall = onBridge(c);
        const f = pool[k], q = road.kappa / (1 - road.kappa * line), skew = (lineAt(at.s + 0.3, k) - lineAt(at.s - 0.3, k)) / 0.6 * out, m = 1 / Math.hypot(1, rail ? skew : 0), ax = (tx - (rail ? tz * skew : 0)) * m,
          az = (tz + (rail ? tx * skew : 0)) * m;
        f.x = road.x - tz * line; f.z = road.z + tx * line; f.y = track.surfaceY(at.s, line); f.tx = ax; f.tz = az; f.nx = az * out; f.nz = -ax * out; f.bend = -out * q; f.rise = road.ty * l;
        f.from = a < REACH ? edge(c - a / 2, c - (a + 1) / 2, k) - at.s : -99; f.to = b < REACH ? edge(c + b / 2, c + (b + 1) / 2, k) - at.s : 99; f.h = wall ? WALL_H : RAIL_H; f.wide = wall ? WALL_WIDE : RAIL_WIDE;
        f.stuff = wall ? 'stone' : 'steel'; fences.push(f);
      }
    },
  };
  return o;
}

/** How far (x, z) is on the road's side of the face of a fence, and the ground of the fence beside it. */
export const besideFence = (f: Fence, x: number, z: number): number => { const dx = x - f.x, dz = z - f.z, a = dx * f.tx + dz * f.tz; return dx * f.nx + dz * f.nz - f.bend / 2 * a * a; };
