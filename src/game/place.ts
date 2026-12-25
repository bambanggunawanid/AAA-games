/** Where somebody falls: ground, rails, firm things and cars, in the form in which src/game/body.ts asks for them.
 *  roadPlace() answers from the same track, land and obstacles that the rider rides on. Tests make smaller places of their own. */
import type { Surface } from '../audio/types.ts';
import type { Ground } from './types.ts';
import { TrackFlag } from './types.ts';
import type { Hazards, Solid } from './obstacles.ts';
import type { Traffic } from './traffic.ts';
import { lerp, smooth } from './math.ts';
import { SHOULDER, fenceAt, heightAt, newSample, type Road } from './track.ts';

/** A rail or a parapet, as seen from the spot that was looked at: straight enough there, with the bend of the road. */
export interface Fence {
  x: number; y: number; z: number;             // the foot of its face, right beside that spot
  tx: number; tz: number;                      // level unit vector down the road
  nx: number; nz: number;                      // level unit vector from the face toward the road
  bend: number;                                // 1/m, positive where the face curves toward the road
  rise: number;                                // metres it climbs per level metre along (tx, tz)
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

/** `s`: where on the road to begin looking, for a road that comes past itself. */
export function roadPlace(track: Road, ground: Ground, hazards: Pick<Hazards, 'near'>, traffic: Place['traffic'], s = 0): Place & { s: number } {
  const road = newSample(), at = { s, d: 0 }, spot = { s, d: 0 }, pool: Fence[] = [0, 1].map(() => ({ x: 0, y: 0, z: 0, tx: 0, tz: 1, nx: 1, nz: 0, bend: 0, rise: 0, h: 0, wide: 0, stuff: 'steel' })), fences: Fence[] = [];
  const deck = track.data.bridge, railed = [-1, 1].map(at => [TrackFlag.RailLeft, TrackFlag.RailRight].map(f => (track.flagsAt(at < 0 ? deck.s0 - 2 : deck.s1 + 2) & f) !== 0));
  /** Metres beyond the asphalt at which the face of rail or parapet stands at s, on the left (0) or the right (1). */
  const lineAt = (s: number, k: number, bridge: boolean): number => { const w = fenceAt(track, s, bridge); if (!bridge) return w; const a = s - deck.s0, b = deck.s1 - s, near = Math.min(railed[0][k] ? a : 99, railed[1][k] ? b : 99); return near < FUNNEL ? lerp(fenceAt(track, deck.s1, false), w, smooth(0, FUNNEL, near)) : w; };
  const o = {
    s, d: 0, tx: 0, tz: 1, left: 9, right: 9, surface: 'asphalt' as Surface, fences, traffic, near: (x: number, z: number) => hazards.near(x, z),
    height(x: number, z: number) { track.projectTo(x, z, at.s, spot); return heightAt(track, ground, x, z, spot.s, spot.d, (track.flagsAt(spot.s) & TrackFlag.Bridge) !== 0); },
    look(x: number, z: number) {
      track.projectTo(x, z, o.s, at); track.at(at.s, road); o.s = at.s; o.d = at.d; const l = 1 / Math.hypot(road.tx, road.tz), tx = road.tx * l, tz = road.tz * l, bridge = (road.flags & TrackFlag.Bridge) !== 0, over = Math.abs(at.d) - (at.d < 0 ? road.hwl : road.hwr);
      o.tx = tx; o.tz = tz; o.surface = bridge ? 'concrete' : over <= 0 ? 'asphalt' : over <= SHOULDER ? 'gravel' : 'grass'; fences.length = 0;
      for (let k = 0; k < 2; k++) {
        const out = k ? 1 : -1, hw = k ? road.hwr : road.hwl, rail = bridge || (road.flags & (k ? TrackFlag.RailRight : TrackFlag.RailLeft)) !== 0, line = (hw + (rail ? lineAt(at.s, k, bridge) : SHOULDER)) * out, free = (line - at.d) * out;
        if (k) o.right = free; else o.left = free; if (!rail || Math.abs(free) > NEAR) continue;
        const f = pool[k], c = road.kappa / (1 - road.kappa * line), skew = (lineAt(at.s + 0.3, k, bridge) - lineAt(at.s - 0.3, k, bridge)) / 0.6 * out, m = 1 / Math.hypot(1, skew), ax = (tx - tz * skew) * m, az = (tz + tx * skew) * m; f.x = road.x - tz * line; f.z = road.z + tx * line; f.y = track.surfaceY(at.s, line); f.tx = ax; f.tz = az; f.nx = az * out; f.nz = -ax * out; f.bend = -out * c; f.rise = road.ty * l; f.h = bridge ? WALL_H : RAIL_H; f.wide = bridge ? WALL_WIDE : RAIL_WIDE; f.stuff = bridge ? 'stone' : 'steel'; fences.push(f);
      }
    },
  };
  return o;
}

/** How far (x, z) is on the road's side of the face of a fence, and the ground of the fence beside it. */
export const besideFence = (f: Fence, x: number, z: number): number => { const dx = x - f.x, dz = z - f.z, a = dx * f.tx + dz * f.tz; return dx * f.nx + dz * f.nz - f.bend / 2 * a * a; };
