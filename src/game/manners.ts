/** How riders, boards and lenses keep out of cars as long as nobody falls. A car drives by seed and clock, it neither stops nor leaves its lane, so everybody else has to give way:
 *  rivals and aliens swerve in time, whoever cannot be hit is pushed aside instead of being driven through, other players are drawn beside a car, the camera moves over.
 *  What a car looks like is asked of one function only, `skin`. */
import { RiderFlags, type RiderNetState } from '../net/types.ts';
import type { CarView, RiderState } from './types.ts';
import { clamp, clamp01, lerp, smooth, wrap } from './math.ts';
import { Gear, type GearId } from './roster.ts';
import { newSample, type Road, type RoadPos } from './track.ts';
import { CAR, newCar, type Traffic } from './traffic.ts';
import { G, T } from './tuning.ts';

/* ---------- a car ---------- */

type Box = readonly [half: number, floor: number, top: number, tail: number, nose: number];
/** Stand-in for the exact shapes: what is drawn of each car as a few boxes, measured on the models. Body, bumpers, cabin with its windscreen, load, mirrors. */
const BOXES: Record<CarView['kind'], readonly Box[]> = {
  wagon: [[0.99, 0, 0.92, -2.6, 2.64], [0.95, 0, 0.57, -2.78, 2.78], [0.86, 0.92, 1.6, -2.42, 0.42], [0.86, 0.92, 1.3, 0, 0.68], [0.93, 0.92, 1.03, -2.5, 1.2], [1.13, 0.94, 1.16, 0.6, 0.71]],
  van: [[0.88, 0, 1.16, -2.26, 2.3], [0.92, 0, 0.56, -2.15, -1.8], [0.45, 0, 1.15, 2.2, 2.44], [0.85, 1.16, 1.92, -2.05, 1.72], [0.81, 1.16, 1.74, 1.5, 1.9], [0.72, 1.16, 1.44, 1.5, 2.1], [0.62, 1.9, 2.07, -2, 0.95], [1.11, 1.16, 1.46, 1.64, 1.76]],
  pickup: [[0.87, 0, 0.98, -2.35, 2.34], [0.8, 0, 0.57, -2.44, 2.46], [0.74, 0.98, 1.58, -0.46, 0.4], [0.74, 0.98, 1.28, 0, 0.76], [0.74, 0.98, 1.06, 0, 1], [0.62, 0.98, 1.45, -2.2, -0.56], [1.05, 0.98, 1.14, 0.53, 0.62]],
};
/** Metres from a point to what is drawn of a car, negative inside. The point is given in the car's own frame: x to its left, where riders pass, y up from the road, z to its nose.
 *  Nothing slips under a car: it reaches down to the road. The exact shape goes in here, and nowhere else. */
export function skin(kind: CarView['kind'], x: number, y: number, z: number): number {
  let best = Infinity;
  for (const [half, floor, top, tail, nose] of BOXES[kind]) {
    const a = Math.abs(x) - half, b = Math.max(floor > 0 ? floor - y : -Infinity, y - top), c = Math.max(tail - z, z - nose), most = Math.max(a, b, c);
    const d = most <= 0 ? most : Math.hypot(Math.max(a, 0), Math.max(b, 0), Math.max(c, 0)); if (d < best) best = d;
  }
  return best;
}
/** From the middle to the mirrors of the widest car, to the farther end of the longest, and the top of the highest. */
export const WIDE = 1.14, LONG = 2.8, TALL = 2.1;

/** The axes of the car that is looked at, in the world: left, up, ahead. See `Traffic` for the order of the turns. */
const ax = new Float64Array(9); let ox = 0, oy = 0, oz = 0, kind: CarView['kind'] = 'wagon';
const p = { x: 0, y: 0, z: 0 };
export function look(c: CarView): void {
  const sy = Math.sin(c.yaw), cy = Math.cos(c.yaw), sp = Math.sin(c.pitch), cp = Math.cos(c.pitch), sr = Math.sin(c.roll), cr = Math.cos(c.roll);
  ox = c.x; oy = c.y; oz = c.z; kind = c.kind;
  ax[0] = cy * cr - sy * sp * sr; ax[1] = cp * sr; ax[2] = -sy * cr - cy * sp * sr;
  ax[3] = -cy * sr - sy * sp * cr; ax[4] = cp * cr; ax[5] = sy * sr - cy * sp * cr;
  ax[6] = sy * cp; ax[7] = sp; ax[8] = cy * cp;
}
/** A point of the world in the frame of that car. The result is reused. */
export function into(x: number, y: number, z: number): { x: number; y: number; z: number } {
  const dx = x - ox, dy = y - oy, dz = z - oz;
  p.x = dx * ax[0] + dy * ax[1] + dz * ax[2]; p.y = dx * ax[3] + dy * ax[4] + dz * ax[5]; p.z = dx * ax[6] + dy * ax[7] + dz * ax[8]; return p;
}

/* ---------- a rider ---------- */

export type Pose = Pick<RiderNetState, 'x' | 'y' | 'z' | 'yaw' | 'board' | 'lean' | 'crouch' | 'slide'>;
/** How a body stands on what it rides, measured on what is drawn. Metres to the right of the middle at full lean to the left and to the right for chest, head and hips,
 *  the same for the front and the rear knee standing and tucked, and how much higher everything is standing, tucked and in a slide than on a board. */
const BUILD = {
  board: { chest: [-0.31, 0.44], head: [-0.37, 0.52], hips: [-0.33, 0.4], front: [0.05, -0.31], rear: [0.2, 0.33], up: [0, 0, 0] },
  shoes: { chest: [-0.5, 0.48], head: [-0.71, 0.7], hips: [-0.34, 0.34], front: [-0.23, -0.36], rear: [0.25, 0.37], up: [-0.09, 0, 0] },
  hover: { chest: [-0.45, 0.6], head: [-0.47, 0.7], hips: [-0.44, 0.5], front: [0.1, -0.2], rear: [0.26, 0.38], up: [0.35, 0.22, 0.56] },
} as const;
/** Somebody riding as balls, four numbers each: his place in the frame of the car that is looked at, and how thick he is there. Chest, head, hips, both knees, both ends of the board.
 *  Arms are left out, they fold when a car comes too near. */
const ball = new Float64Array(28);
/** Where the middle of the board is in that frame. */
const mid = { x: 0, y: 0, z: 0 };

export function stand(o: Pose, gear: GearId): void {
  const shoes = gear === Gear.Shoes, hover = gear === Gear.Hover, B = shoes ? BUILD.shoes : hover ? BUILD.hover : BUILD.board, [up0, up1, up2] = B.up;
  const q = into(o.x, o.y, o.z), mx = mid.x = q.x, my = mid.y = q.y, mz = mid.z = q.z;
  // the way he goes and the way his board points, level with the car: a body that hangs into a slide turns with the board
  const axis = (w: number): [number, number] => { const sx = Math.sin(w), cx = Math.cos(w), fx = sx * ax[0] + cx * ax[2], fz = sx * ax[6] + cx * ax[8], l = 1 / (Math.hypot(fx, fz) || 1); return [fx * l, fz * l]; };
  const [ux, uz] = axis(o.yaw), [vx, vz] = shoes ? [ux, uz] : axis(o.yaw + o.board), s = (shoes ? 0.35 : 1) * clamp01(o.slide), left = Math.max(0, -o.lean), right = Math.max(0, o.lean), dir = o.lean < 0 ? -1 : 1;
  const k = clamp01(o.crouch) * (1 - 0.5 * (left + right)), down = 0.25 * left + 0.14 * right, out = (p: readonly [number, number]) => p[0] * left + p[1] * right; let n = 0;
  /** Riding: to his right, up, ahead; the same three in a slide, seen from the board; and how thick, with two fingers to spare. */
  const put = (r0: number, h0: number, f0: number, r1: number, h1: number, f1: number, thick: number) => {
    const r = r0 * (1 - s), f = f0 * (1 - s), e = r1 * s, g = f1 * s;
    ball[n++] = mx - r * uz + f * ux - e * vz + g * vx; ball[n++] = my + lerp(h0, h1, s); ball[n++] = mz + r * ux + f * uz + e * vx + g * vz; ball[n++] = thick;
  };
  put(0.03 + out(B.chest), lerp(1.18 - down + up0, 0.65 + up1, k), 0.1 + 0.15 * k, 0.49 * dir, 0.54 + up2, 0.12, 0.27);
  put(0.1 + out(B.head), lerp(1.47 - down + up0, 0.79 + up1, k), 0.28 + 0.22 * k, 0.62 * dir, 0.72 + up2, 0.34, 0.17);
  put(out(B.hips), lerp(0.92 - down + up0, 0.61 + up1, k), -0.05 * k, 0.33 * dir, 0.42 + up2, -0.08, 0.25);
  put(lerp(B.front[0], B.front[1], k) + out([-0.24, 0.25]), 0.6 - 0.05 * k + up1, 0.34, 0.38 * dir, 0.44 + 0.7 * up2, 0.38, 0.15);
  put(lerp(B.rear[0], B.rear[1], k) + out([-0.16, 0.18]), 0.52 - 0.1 * k + up1, -0.08, dir < 0 ? 0.02 : 0.38, 0.35 + 0.7 * up2, -0.05, 0.15);
  // the board, or two shoes side by side
  const half = shoes ? 0.1 : gear === Gear.Jet ? 0.43 : 0.36, h = hover ? 0.3 : 0.1, r = hover ? 0.2 : 0.15;
  for (const e of [half, -half]) { ball[n++] = mx + (shoes ? -e * vz : e * vx); ball[n++] = my + h; ball[n++] = mz + (shoes ? e * vx : e * vz); ball[n++] = r; }
}
/** How far he reaches from the middle of his board toward one side of the car, `side` 1 = its left. */
export function reach(side: number): number {
  let most = 0; for (let i = 0; i < 28; i += 4) most = Math.max(most, side * (ball[i] - mid.x) + ball[i + 3]); return most;
}
/** Where a ball of radius r stops that comes from the side of the car (1 = its left) at this height and place along it, measured from the middle of the car. */
function flank(side: number, y: number, z: number, r: number, until: number): number {
  let at = 2.6; for (let k = 0; k < 24 && at > until; k++) { const d = skin(kind, at * side, y, z) - r; if (d < 0.002) break; at -= d; } return at;
}
/** Metres he has to go to that side until nothing of him touches the car; 0 when nothing does. */
export function apart(side: number): number {
  let most = 0; for (let i = 0; i < 28; i += 4) { const x = ball[i] * side; most = Math.max(most, flank(side, ball[i + 1], ball[i + 2], ball[i + 3], x) - x); } return most;
}
/** The same toward its nose (1) or its tail (-1). */
export function before(side: number): number {
  let most = 0;
  for (let i = 0; i < 28; i += 4) {
    const x = ball[i], y = ball[i + 1], r = ball[i + 3], z = ball[i + 2] * side; let at = 4.2;
    for (let k = 0; k < 24 && at > z; k++) { const d = skin(kind, x, y, at * side) - r; if (d < 0.002) break; at -= d; }
    most = Math.max(most, at - z);
  }
  return most;
}
/** How wide a car is on one side at every tenth of a metre up and every fifth along, and so much less for every metre before its nose and behind its tail: arms fold before the car is there. */
const ROWS = 23, COLS = 29, NARROWS = 0.14, widths = new Map<CarView['kind'], [Float32Array, Float32Array]>();
function widthsOf(k: CarView['kind']): [Float32Array, Float32Array] {
  let w = widths.get(k); if (w) return w; const was = kind; kind = k;
  w = [-1, 1].map(side => {
    const o = Float32Array.from({ length: ROWS * COLS }, (_, i) => flank(side, ((i / COLS) | 0) / 10, (i % COLS - 14) / 5, 0.08, 0));
    for (let i = 1; i < o.length; i++) if (i % COLS) o[i] = Math.max(o[i], o[i - 1] - NARROWS / 5); for (let i = o.length - 2; i >= 0; i--) if (i % COLS < COLS - 1) o[i] = Math.max(o[i], o[i + 1] - NARROWS / 5); return o;
  }) as [Float32Array, Float32Array]; kind = was; widths.set(k, w); return w;
}
/** How many metres an elbow or a hand at a point of the world would have to go to that side for the car that is looked at. */
export function wall(side: number, x: number, y: number, z: number): number {
  const q = into(x, y, z), w = widthsOf(kind)[side > 0 ? 1 : 0], row = clamp(Math.round(q.y * 10), 0, ROWS - 1) * COLS, f = clamp(q.z * 5 + 14, 0, COLS - 1.001), i = f | 0;
  return lerp(w[row + i], w[row + i + 1], f - i) - NARROWS * Math.max(0, Math.abs(q.z) - LONG) - q.x * side;
}
const touches = (): boolean => { for (let i = 0; i < 28; i += 4) if (skin(kind, ball[i], ball[i + 1], ball[i + 2]) < ball[i + 3]) return true; return false; };

/* ---------- giving way ---------- */

/** What anybody has to know about the cars: where each of them is, at any time. */
export type Passing = Pick<Traffic, 'count' | 'where' | 'pose'>;

/** Nothing that is drawn of a rival reaches farther to his side, arms thrown up or a hand on the road: people, aliens. And the air that is left between that and a car. */
const ARMS = [1, 1.12] as const, AIR = 0.1;
/** So many metres before a car a rival begins to go aside, and has done it; so many behind it he begins to come back, and is where he was. */
const SEES = 75, READY = 12, PAST = 6, BACK = 60;
/** Clipped by less than this it is the side of a car, not its front. */
const EDGE = 0.24;
/** x above w, nothing below -w and round in between: whoever is far enough off already stays where he is. */
const soft = (x: number, w: number) => (x <= -w ? 0 : x >= w ? x : (x + w) * (x + w) / (4 * w));
/** 0 .. 1: how much of the way aside is due while a car is `ahead` seconds before somebody or has been past him for `ago` seconds. */
const due = (ahead: number, ago: number, early: number, late: number) => (ahead > 0 ? 1 - smooth(0.08, early, ahead) : ago > 0 ? 1 - smooth(0, late, ago) : 1);

/** Contact with a car. `lap`: how far he sticks into it sideways; n: the way out in the world, level; `depth`: how far that is. */
export interface Hit { lap: number; nx: number; nz: number; depth: number }
export type Manners = ReturnType<typeof createManners>;

/** `cars`: all of them, the same for everybody; `seen`: without those that are kept out of this client's picture. */
export function createManners(track: Road, cars: Passing, aliens = false, seen: Passing = cars) {
  const road = newSample(), at: RoadPos = { s: 0, d: 0 }, car = newCar(), hit: Hit = { lap: 0, nx: 0, nz: 0, depth: 0 }, move = { x: 0, z: 0 };

  /** The farthest to the left that the middle of somebody may be beside a car at s: its lane, what it wanders in it, its mirrors, and its nose and tail, which stick out of the lane in a left bend. */
  const edge = (s: number) => { const k = Math.max(0, -track.kappaAt(s)); return CAR.lane - (track.halfWidth(s, -1) - 3.9) * 0.4 + 0.12 + WIDE + LONG * LONG * k / (2 - 2 * k) + AIR; };

  /* rivals: how far each has gone aside is worked out anew from where all of them and the cars are at that moment, so that every client sees the same */
  const MOST = 16, S0 = new Float64Array(MOST), D0 = S0.slice(), VS = S0.slice(), VD = S0.slice(), S = S0.slice(), D = S0.slice(), was = S0.slice(), is = S0.slice(), soon = S0.slice(), order: number[] = [], H = 0.1;
  let n = 0;
  function sway(ms: number, dt: number, by: Float64Array): boolean {
    let any = false; order.length = 0;
    for (let j = 0; j < n; j++) { S[j] = S0[j] + VS[j] * dt; D[j] = D0[j] + VD[j] * dt; by[j] = 0; is1[j] = 1; }
    for (let i = 0; i < cars.count; i++) {
      const s = cars.where(i, ms); if (s < 0) continue;
      for (let j = 0; j < n; j++) { const g = s - S[j]; if (g < SEES && g > -BACK) is1[j] *= g > 0 ? smooth(READY, SEES, g) : smooth(PAST, BACK, -g); }
    }
    for (let j = 0; j < n; j++) {
      // cars stay away from the grid as long as somebody stands on it
      const near = (1 - is1[j]) * smooth(track.start + 5, track.start + 45, S[j]); if (near > 0) { by[j] = near * soft(edge(S[j]) + ARMS[aliens ? 1 : 0] - D[j], 0.25); any ||= by[j] > 0; }
      let k = order.length; while (k > 0 && D[order[k - 1]] > D[j]) k--; order.splice(k, 0, j);
    }
    if (!any) return false;
    // from left to right: who goes aside takes those beside him along
    for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) {
      const i = order[a], j = order[b], along = Math.abs(S[i] - S[j]), across = D[j] - D[i]; if (by[i] <= 0 || along > 3.4 || across < 0.1) continue;
      // all of it for whoever rides right beside him, less the farther off he is, and nothing for the one who only follows
      const share = by[i] * (1 - smooth(1.8, 3.4, along)) * smooth(0.1, 0.95, across) * (1 - smooth(0.95, 2.2, across)), more = soft(share - by[j], Math.min(0.15, share / 2));
      by[j] += Math.min(more, Math.max(0, track.halfWidth(S[j], 1) - 0.8 - D[j] - by[j]));
    }
    return true;
  }
  const is1 = S0.slice();
  /** Rivals and aliens go aside for cars: moves the states to where they are at race clock `ms`. */
  function give(list: readonly RiderNetState[], ms: number): void {
    n = Math.min(MOST, list.length);
    for (let j = 0; j < n; j++) {
      const o = list[j]; if (o.flags & RiderFlags.Gone) { S0[j] = -1e6; D0[j] = 99; VS[j] = VD[j] = 0; continue; }
      track.projectTo(o.x, o.z, o.s, at); track.at(at.s, road); const l = 1 / Math.hypot(road.tx, road.tz);
      S0[j] = at.s; D0[j] = at.d; VS[j] = (o.vx * road.tx + o.vz * road.tz) * l / (1 - road.kappa * at.d); VD[j] = (o.vz * road.tx - o.vx * road.tz) * l;
    }
    const a = sway(ms - H * 1000, -H, was), b = sway(ms, 0, is), c = sway(ms + H * 1000, H, soon); if (!a && !b && !c) return;
    for (let j = 0; j < n; j++) {
      const by = is[j], rate = (soon[j] - was[j]) / (2 * H), push = (soon[j] - 2 * by + was[j]) / (H * H); if (!by && !rate) continue;
      const o = list[j], s = S0[j], d = D0[j]; track.at(s, road); const l = 1 / Math.hypot(road.tx, road.tz), fx = road.tx * l, fz = road.tz * l, v = o.vx * fx + o.vz * fz, more = v * ((1 - road.kappa * (d + by)) / (1 - road.kappa * d) - 1);
      o.x -= fz * by; o.z += fx * by; o.y += track.surfaceY(s, d + by) - track.surfaceY(s, d);
      o.vx += more * fx - fz * rate; o.vz += more * fz + fx * rate; o.vy -= Math.tan(road.bank) * rate;
      o.yaw = wrap(o.yaw - Math.atan2(rate, Math.max(4, Math.abs(v)))); o.lean = clamp(o.lean + clamp(push / (T.overAsk * T.gripRoad * G), -0.3, 0.3), -1, 1);
    }
  }

  /** How far somebody at (x along the car, his d on the road) is to the car's left: on the road as long as it is far off, because both follow the bend. */
  const beside1 = (d: number, c: CarView) => lerp(mid.x, d - c.d, smooth(3, 7, Math.abs(mid.z)));
  /** How fast car and somebody come toward each other. */
  const closing = (c: CarView, vx: number, vy: number, vz: number) => c.speed - vx * ax[6] - vy * ax[7] - vz * ax[8];

  /** Somebody who cannot be hit goes aside in time: speed toward the car's left in m/s, 0 when it passes him, or he passes over it. */
  function flee(c: CarView, o: RiderState, gear: GearId): number {
    look(c); stand(o, gear); const v = closing(c, o.vx, o.vy, o.vz), far = mid.z - LONG - 0.6; if (v < 1 || mid.z < -LONG - 0.6 || far > v * 0.9) return 0;
    const t = Math.max(0, far / v), x = beside1(o.d, c); if (mid.y + (o.vy - c.speed * ax[7]) * t > TALL + 0.1) return 0;
    const side = x > -0.4 ? 1 : -1, need = WIDE + reach(-side) + 0.06 - side * x; return need > 0 ? side * Math.min(9, need / Math.max(0.05, t - 0.06)) : 0;
  }
  /** What is still in the car then it pushes out at once: aside, and as long as he is in front of it also ahead of it. Metres in the world, or null. */
  function shove(c: CarView, o: RiderState, gear: GearId): { x: number; z: number } | null {
    look(c); stand(o, gear); if (!touches()) return null;
    const side = mid.x > -0.4 ? 1 : -1, lap = apart(side), end = mid.z >= 0 ? 1 : -1, back = lap > 0.2 ? before(end) : 0, step = back > 0 && back < 1 ? 0.2 : lap, l = 1 / Math.hypot(ax[0], ax[2]);
    move.x = ax[0] * l * side * step; move.z = ax[2] * l * side * step; if (step < lap) { move.x += ax[6] * end * back; move.z += ax[8] * end * back; } return move;
  }
  /** Does somebody who rides, or flies over it, touch car c? */
  function meet(c: CarView, o: Pose, gear: GearId): Hit | null {
    look(c); stand(o, gear); if (!touches()) return null;
    const side = mid.x >= 0 ? 1 : -1, end = mid.z >= 0 ? 1 : -1, a = (hit.lap = apart(side)) < EDGE ? 0 : 6, l = (a ? end : side) / Math.hypot(ax[a], ax[a + 2]);
    hit.nx = ax[a] * l; hit.nz = ax[a + 2] * l; hit.depth = a ? before(end) : hit.lap; return hit;
  }

  /* other players: only drawn differently, everything else goes by what they say */
  interface Shown { state: RiderNetState; car: number; side: number; off: number }
  const shown = new Map<string, Shown>();
  /** Another player as he is drawn at race clock `ms`. The network may still show him riding on into a car that he has just hit on his own screen: until his fall arrives he is beside it. */
  function beside(id: string, o: RiderNetState, gear: GearId, ms: number): RiderNetState {
    let e = shown.get(id), off = 0; const down = (o.flags & RiderFlags.Crashed) !== 0;
    for (let i = 0; i < seen.count; i++) {
      const s = seen.where(i, ms); if (s < 0 || Math.abs(s - o.s) > 45 || !seen.pose(i, ms, car)) continue;
      look(car); stand(o, gear); const v = Math.max(2, closing(car, o.vx, o.vy, o.vz)), w = due((mid.z - LONG - 0.6) / v, (-mid.z - LONG - 0.6) / v, 0.5, 0.45); if (w <= 0 || mid.y > TALL) { if (e?.car === i) e.car = -1; continue; }
      track.projectTo(o.x, o.z, o.s, at); const x = beside1(at.d, car); if (!e) shown.set(id, e = { state: { ...o }, car: -1, side: 1, off: 0 }); if (e.car !== i) { e.car = i; e.side = x > -0.5 ? 1 : -1; }
      off += e.side * w * soft(WIDE + (down ? 0.9 : reach(-e.side)) + 0.05 - e.side * x, 0.12);
    }
    if (!e) return o;
    // whoever lies there has been pushed aside for good
    if (down) { if (Math.abs(off) < Math.abs(e.off)) off = e.off; else e.off = off; } else e.off = 0;
    if (Math.abs(off) < 1e-3) return o;
    track.projectTo(o.x, o.z, o.s, at); track.at(at.s, road); const l = 1 / Math.hypot(road.tx, road.tz), to = off > 0 ? Math.max(at.d, Math.min(at.d + off, track.halfWidth(at.s, 1) + 0.6)) : at.d + off, by = to - at.d, q = Object.assign(e.state, o);
    q.x -= road.tz * l * by; q.z += road.tx * l * by; q.y += track.surfaceY(at.s, to) - track.surfaceY(at.s, at.d); return q;
  }
  return { give, flee, shove, meet, beside };
}

/* ---------- the camera ---------- */

/** A lens keeps this far from a car: nearer than that the picture is cut open. */
const GLASS = 0.38;
export interface Lens {
  /** Where the lens has to go because of cars, metres in the world: aside before one is there, and back when it has gone. */
  aside(ms: number, s: number, x: number, y: number, z: number, vx: number, vz: number): { x: number; z: number };
  /** What cars do within the next moments to a lens that stays where it is and looks at (tx, ty, tz): 0 nothing, 1 one hides him, 2 one drives through the lens. */
  trouble(ms: number, s: number, x: number, y: number, z: number, tx: number, ty: number, tz: number): 0 | 1 | 2;
}
export function createLens(track: Road, cars: Passing): Lens {
  const car = newCar(), at: RoadPos = { s: 0, d: 0 }, by = { x: 0, z: 0 }, sides = new Map<number, number>();
  return {
    aside(ms, s, x, y, z, vx, vz) {
      by.x = by.z = 0;
      for (let i = 0; i < cars.count; i++) {
        const c = cars.where(i, ms); if (c < 0 || Math.abs(c - s) > 45 || !cars.pose(i, ms, car)) { sides.delete(i); continue; }
        look(car); const q = into(x, y, z), v = Math.max(3, car.speed - vx * ax[6] - vz * ax[8]), w = due((q.z - LONG - 0.2) / v, (-q.z - LONG - 0.2) / v, 0.6, 0.5) * (1 - smooth(TALL + 0.1, TALL + 0.6, q.y)); if (w <= 0) { sides.delete(i); continue; }
        const near = q.x, far = smooth(3, 7, Math.abs(q.z)); track.projectTo(x, z, s, at); const right = lerp(near, at.d - car.d, far); let side = sides.get(i); if (side === undefined) sides.set(i, side = right > -0.3 ? 1 : -1);
        const go = side * w * soft(WIDE + GLASS - side * right, 0.15), l = 1 / Math.hypot(ax[0], ax[2]); by.x += ax[0] * l * go; by.z += ax[2] * l * go;
      }
      return by;
    },
    trouble(ms, s, x, y, z, tx, ty, tz) {
      let hides = false;
      for (let i = 0; i < cars.count; i++) {
        const c = cars.where(i, ms); if (c < s - 12 || c > s + 40 || c < 0) continue;
        for (let k = 0; k < 7; k++) {
          if (!cars.pose(i, ms + k * 220, car)) break; look(car); const q = into(x, y, z); if (Math.abs(q.z) < LONG + 0.5 && Math.abs(q.x) < WIDE + GLASS && q.y < TALL + 0.3) return 2;
          for (let f = 1; f < 6 && !hides; f++) { const g = f / 6, e = into(lerp(x, tx, g), lerp(y, ty, g), lerp(z, tz, g)); hides = skin(kind, e.x, e.y, e.z) < 0.1; }
        }
      }
      return hides ? 1 : 0;
    },
  };
}
export const balls = () => ball;
