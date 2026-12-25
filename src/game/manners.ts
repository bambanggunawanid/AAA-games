/** How riders, boards and lenses keep out of cars as long as nobody falls. A car drives by seed and clock, it neither stops nor leaves its lane, so everybody else has to give way:
 *  rivals and aliens swerve in time, whoever cannot be hit is pushed aside instead of being driven through, other players are drawn beside a car, the camera moves over.
 *  What a car looks like is asked of one function only, `skin`; `reshape` puts a better one in its place. */
import { RiderFlags, type RiderNetState } from '../net/types.ts';
import type { CarView, RiderState } from './types.ts';
import { clamp, clamp01, lerp, smooth, wrap } from './math.ts';
import { Gear, type GearId } from './roster.ts';
import { probe, type Shapes } from './shapes.ts';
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
const boxes = (kind: CarView['kind'], x: number, y: number, z: number): number => {
  let best = Infinity;
  for (const [half, floor, top, tail, nose] of BOXES[kind]) {
    const a = Math.abs(x) - half, b = Math.max(floor > 0 ? floor - y : -Infinity, y - top), c = Math.max(tail - z, z - nose), most = Math.max(a, b, c);
    const d = most <= 0 ? most : Math.hypot(Math.max(a, 0), Math.max(b, 0), Math.max(c, 0)); if (d < best) best = d;
  }
  return best;
};
/** Metres from a point to what is drawn of a car, negative inside. The point is given in the car's own frame: x to its left, where riders pass, y up from the road, z to its nose.
 *  Nothing slips under a car: it reaches down to the road. Everything in this file learns only from here what a car looks like. */
export let skin = boxes;
/** Puts the exact shape in place of the boxes, as soon as it is there: `reshape(exactly(shapes))`. */
export function reshape(exact: typeof boxes): void { skin = exact; widths.clear(); }
/** The shapes on which bodies fall (shapes.ts), so that whoever rides and whoever falls meets the same car. */
export const exactly = (s: Shapes): typeof boxes => { const way = new Float64Array(3); return (kind, x, y, z) => probe(s[kind], x, y, z, way); };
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

/** Somebody seen from that car: metres to its left, metres ahead of it, and how fast the two come together. Close to it that is measured in its own frame, farther off along the road:
 *  beyond a hairpin a car is beside him in its frame and fifty metres away. (x, z): he in its frame; s, d: on the road. */
const rel = { x: 0, z: 0, v: 0 };
function meets(c: CarView, x: number, z: number, s: number, d: number, vx: number, vy: number, vz: number): void {
  const gap = c.s - s, k = smooth(3, 7, Math.abs(gap)); rel.x = lerp(x, d - c.d, k); rel.z = lerp(z, gap, k); rel.v = c.speed + lerp(-vx * ax[6] - vy * ax[7] - vz * ax[8], Math.hypot(vx, vz), k);
}

/* ---------- a rider ---------- */

export type Pose = Pick<RiderNetState, 'x' | 'y' | 'z' | 'yaw' | 'board' | 'lean' | 'crouch' | 'slide' | 'flags'> & Partial<Pick<RiderState, 'push' | 'brake' | 'wobble'>>;
/** How a body stands on what it rides, measured on what is drawn. Metres to the right of the middle at full lean to the left and to the right for chest, head and hips,
 *  the same for the front and the rear knee standing and tucked, how far the head is ahead of him standing and tucked, how high and how far ahead the hands are standing and tucked,
 *  how much farther the chest hangs to the left with arms spread for braking, and how much higher everything is standing, tucked and in a slide than on a board. */
const BUILD = {
  board: { chest: [-0.36, 0.44], head: [-0.37, 0.52], hips: [-0.33, 0.4], front: [0.05, -0.25], rear: [0.19, 0.27], ahead: [0.3, 0.52], hands: [0.75, 0.4, 0.75, 0.2], spread: 0.07, up: [0, 0, 0] },
  shoes: { chest: [-0.6, 0.48], head: [-0.71, 0.6], hips: [-0.36, 0.34], front: [-0.17, -0.31], rear: [0.16, 0.29], ahead: [0.32, 0.68], hands: [0.72, 0.38, 0.7, 0.74], spread: 0, up: [-0.09, 0, 0] },
  hover: { chest: [-0.45, 0.7], head: [-0.47, 0.74], hips: [-0.44, 0.5], front: [0.1, -0.2], rear: [0.2, 0.32], ahead: [0.56, 0.68], hands: [1.2, 0.7, 0.5, 0.78], spread: 0.2, up: [0.35, 0.22, 0.56] },
} as const;
/** Big Otto is broader all over than those on whom the numbers above were measured, m. */
const STOUT = { who: 2, by: 0.04 };
/** How he is drawn: a body comes a little after what is said about it, see `update` in engine/riders.ts. `side`: he slides hanging to his left (-1) or right (1). `girth`: so much stouter he is, m. */
export interface Shape { lean: number; crouch: number; slide: number; side: number; push: number; brake: number; leap: number; down: number; readonly girth: number }
export const newShape = (who = 0): Shape => ({ lean: 0, crouch: 0, slide: 0, side: 0, push: 0, brake: 0, leap: 0, down: 0, girth: who === STOUT.who ? STOUT.by : 0 });
/** Brings a shape up to date `dt` seconds after the last time, or at once. */
export function follow(e: Shape, o: Pose, dt = Infinity): Shape {
  const go = (x: number, to: number, rate: number) => to + (x - to) * Math.exp(-rate * dt), on = (f: number) => ((o.flags & f) === f ? 1 : 0), slide = clamp01(o.slide);
  if (slide > 0.05) e.side = go(e.side, Math.abs(o.board) > 0.12 ? -Math.sign(o.board) : o.lean < 0 ? -1 : 1, 14);
  e.lean = go(e.lean, o.lean, 14); e.crouch = go(e.crouch, clamp01(o.crouch), 12); e.slide = go(e.slide, slide, 11);
  e.push = go(e.push, on(RiderFlags.Pushing), 9); e.brake = go(e.brake, o.brake ?? on(RiderFlags.Braking), 7); e.leap = go(e.leap, on(RiderFlags.Airborne | RiderFlags.Skill), 10); e.down = go(e.down, on(RiderFlags.Crashed), 9); return e;
}
const settled = newShape();
/** Somebody riding as balls, four numbers each: his place in the frame of the car that is looked at, and how thick he is there. Chest, head, hips, both knees,
 *  hands in front of him, both ends of the board. Arms at his sides are left out, they fold when a car comes too near. */
const N = 32, ball = new Float64Array(N);
/** Where the middle of the board is in that frame. */
const mid = { x: 0, y: 0, z: 0 };

export function stand(o: Pose, gear: GearId, e = follow(settled, o)): void {
  const shoes = gear === Gear.Shoes, hover = gear === Gear.Hover, B = shoes ? BUILD.shoes : hover ? BUILD.hover : BUILD.board, [up0, up1, up2] = B.up, q = into(o.x, o.y, o.z), mx = mid.x = q.x, my = mid.y = q.y, mz = mid.z = q.z;
  // the way he goes and the way his board points, level with the car: a body that hangs into a slide turns with the board
  const axis = (w: number): [number, number] => { const sx = Math.sin(w), cx = Math.cos(w), fx = sx * ax[0] + cx * ax[2], fz = sx * ax[6] + cx * ax[8], l = 1 / (Math.hypot(fx, fz) || 1); return [fx * l, fz * l]; };
  const [ux, uz] = axis(o.yaw), [vx, vz] = shoes ? [ux, uz] : axis(o.yaw + o.board);
  const slide = e.slide * (1 - e.leap), lean = e.lean * (shoes ? 1 - slide : hover ? 1.4 - 0.4 * Math.abs(e.lean) : 1), left = Math.max(0, -lean), right = Math.max(0, lean), out = ([to, fro]: readonly [number, number]) => to * left + fro * right;
  // how much of a slide it is, how far out he hangs in it (farther than half when half in it, a body swings round) and to which side; how deep he crouches, how much lower a lean makes him
  const s = (shoes ? 0.35 : 1) * slide, hang = s * (2 - slide), dir = 2 * smooth(-0.6, 0.6, e.side) - 1, k = e.crouch * (1 - 0.5 * (left + right)), down = 0.25 * left + 0.14 * right, shake = 0.05 * (o.wobble ?? 0);
  // whoever pushes bends over the leg that does it; on shoes the legs go far out to both sides, by the stride
  const bow = shoes ? 0 : e.push, legs = shoes ? e.push * (o.push! >= 0 ? clamp(Math.max(1 - 3.6 * o.push!, 2.8 * o.push! - 1.1), 0.28, 1) : 1) : 0; let n = 0;
  /** Riding: to his right, up, ahead; the same three in a slide, seen from the board; and how thick, with two fingers to spare. */
  const put = (r0: number, h0: number, f0: number, r1: number, h1: number, f1: number, thick: number) => {
    const r = r0 * (1 - s), f = f0 * (1 - s), a = r1 * hang, b = f1 * s;
    ball[n++] = mx - r * uz + f * ux - a * vz + b * vx; ball[n++] = my + lerp(h0, h1, s); ball[n++] = mz + r * ux + f * uz + a * vx + b * vz; ball[n++] = thick + e.girth;
  };
  put(0.03 + 0.09 * bow + 0.13 * e.leap + out(B.chest) - B.spread * e.brake * left, lerp(1.18 - down + up0, 0.65 + up1, k), 0.1 + 0.15 * k + 0.25 * bow, 0.49 * dir, 0.54 + up2, 0.12, 0.27 + shake);
  // in a leap he bends far over to look down to his right
  put(lerp(0.1 + out(B.head), 0.47 + 0.18 * e.lean, e.leap * (2 - e.leap)), lerp(lerp(1.47 - down + up0, 0.79 + up1, k), 0.77, e.leap), lerp(B.ahead[0], B.ahead[1], k) + 0.35 * bow, 0.66 * dir, 0.72 + up2, 0.34, 0.17 + shake);
  put(out(B.hips), lerp(0.92 - down + up0, 0.61 + up1, k), -0.05 * k, 0.33 * dir, 0.42 + up2, -0.08, 0.25);
  put(lerp(lerp(B.front[0], B.front[1], k), 0.28, bow) + out([-0.24, shoes ? 0.08 : 0.25]), 0.6 - 0.05 * k + up1, 0.34, 0.38 * dir, 0.44 + 0.7 * up2, 0.38, 0.18);
  put(lerp(B.rear[0], B.rear[1], k) + out([-0.16, 0.18]), 0.52 - 0.1 * k + up1, -0.08, 0.2 + 0.18 * dir, 0.35 + 0.7 * up2, -0.05, 0.18);
  put(0, lerp(B.hands[0], B.hands[2], e.crouch), lerp(B.hands[1], B.hands[3], e.crouch), 0.3 * dir, 0.45, 0.45, 0.13);
  // the board, or two shoes side by side
  const half = shoes ? 0.1 + 0.36 * legs : gear === Gear.Jet ? 0.43 : 0.36, h = hover ? 0.3 : 0.1 + 0.1 * legs, r = hover ? 0.2 : 0.15, back = -0.28 * legs;
  for (const e of [half, -half]) { ball[n++] = mx + (shoes ? back * vx - e * vz : e * vx); ball[n++] = my + h; ball[n++] = mz + (shoes ? back * vz + e * vx : e * vz); ball[n++] = r; }
}
/** How far he reaches from the middle of his board toward one side of the car, `side` 1 = its left. */
export function reach(side: number): number {
  let most = 0; for (let i = 0; i < N; i += 4) most = Math.max(most, side * (ball[i] - mid.x) + ball[i + 3]); return most;
}
/** Where a ball of radius r stops that comes from the side of the car (1 = its left) at this height and place along it, measured from the middle of the car. */
function flank(side: number, y: number, z: number, r: number, until: number): number {
  let at = 2.6; for (let k = 0; k < 24 && at > until; k++) { const d = skin(kind, at * side, y, z) - r; if (d < 0.002) break; at -= d; } return at;
}
/** Metres he has to go to that side until nothing of him touches the car; 0 when nothing does. */
export function apart(side: number): number {
  let most = 0; for (let i = 0; i < N; i += 4) { const x = ball[i] * side; most = Math.max(most, flank(side, ball[i + 1], ball[i + 2], ball[i + 3], x) - x); } return most;
}
/** The same toward its nose (1) or its tail (-1). */
export function before(side: number): number {
  let most = 0;
  for (let i = 0; i < N; i += 4) {
    const x = ball[i], y = ball[i + 1], r = ball[i + 3], z = ball[i + 2] * side; let at = 4.2;
    for (let k = 0; k < 24 && at > z; k++) { const d = skin(kind, x, y, at * side) - r; if (d < 0.002) break; at -= d; }
    most = Math.max(most, at - z);
  }
  return most;
}
/** How wide a car is on one side at every tenth of a metre up and every fifth along, with room for a thumb, and so much less for every metre before its nose and behind its tail:
 *  arms fold before the car is there. */
const ROWS = 23, COLS = 29, NARROWS = 0.14, FINGERS = 0.08, widths = new Map<CarView['kind'], [Float32Array, Float32Array]>();
function widthsOf(k: CarView['kind']): [Float32Array, Float32Array] {
  let w = widths.get(k); if (w) return w; const was = kind; kind = k;
  w = [-1, 1].map(side => {
    const o = Float32Array.from({ length: ROWS * COLS }, (_, i) => flank(side, ((i / COLS) | 0) / 10, (i % COLS - 14) / 5, FINGERS, 0));
    for (let i = 1; i < o.length; i++) if (i % COLS) o[i] = Math.max(o[i], o[i - 1] - NARROWS / 5); for (let i = o.length - 2; i >= 0; i--) if (i % COLS < COLS - 1) o[i] = Math.max(o[i], o[i + 1] - NARROWS / 5); return o;
  }) as [Float32Array, Float32Array]; kind = was; widths.set(k, w); return w;
}
/** How many metres an elbow or a hand at a point of the world would have to go to that side for the car that is looked at. */
export function wall(side: number, x: number, y: number, z: number): number {
  const q = into(x, y, z), w = widthsOf(kind)[side > 0 ? 1 : 0], row = clamp(Math.round(q.y * 10), 0, ROWS - 1) * COLS, f = clamp(q.z * 5 + 14, 0, COLS - 1.001), i = f | 0;
  return lerp(w[row + i], w[row + i + 1], f - i) - NARROWS * Math.max(0, Math.abs(q.z) - LONG) - q.x * side;
}
const touches = (): boolean => { for (let i = 0; i < N; i += 4) if (skin(kind, ball[i], ball[i + 1], ball[i + 2]) < ball[i + 3]) return true; return false; };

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

/** Somebody who is down, for those who come along: from where to where he lies along the road and across it, and how fast he still goes down it (v) and to the right (u). */
export interface Lying { id: string; from: number; to: number; left: number; right: number; v: number; u: number }
/** From the middle of a rival to somebody whom he passes, m; how fast somebody who slides on the road slows down, m/s2; how fast a rival goes aside at most, m/s. */
const ROUND = 0.75, SLOWS = 5, SWERVE = 3;
/** Seconds until somebody who comes nearer at `close` m/s reaches a body `gap` metres before him that still slides at `v`. */
const catchUp = (gap: number, close: number, v: number): number => {
  const stop = Math.max(0, v) / SLOWS, by = close * stop + SLOWS * stop * stop / 2; return by >= gap ? (Math.sqrt(close * close + 2 * SLOWS * gap) - close) / SLOWS : stop + (gap - by) / Math.max(1, close + Math.max(0, v));
};

/** Contact with a car. `lap`: how far he sticks into it sideways; n: the way out in the world, level; `depth`: how far that is. */
export interface Hit { lap: number; nx: number; nz: number; depth: number }
export type Manners = ReturnType<typeof createManners>;

/** `cars`: all of them, the same for everybody; `seen`: without those that are kept out of this client's picture; `who`: the character of the own rider. */
export function createManners(track: Road, cars: Passing, aliens = false, seen: Passing = cars, who = 0) {
  const road = newSample(), at: RoadPos = { s: 0, d: 0 }, car = newCar(), hit: Hit = { lap: 0, nx: 0, nz: 0, depth: 0 }, move = { x: 0, z: 0 };
  for (const k of ['wagon', 'van', 'pickup'] as const) widthsOf(k);                                  // now, not in the picture in which the first car comes

  /* rivals: how far each has gone aside is worked out anew from where all of them and the cars are at that moment, so that every client sees the same */

  /** Place and speed along and across the road, the farthest left he may be beside a car, the road under him (way it goes, bend, bank, half width), and how far aside he was, is and will be. */
  interface Rival { o: RiderNetState; s: number; d: number; vs: number; vd: number; limit: number; x: number; z: number; bend: number; bank: number; wide: number; by: [number, number, number] }
  const field: Rival[] = [], near: Rival[] = [], coming: { s: number; v: number }[] = [], H = 0.1; let many = 0;

  /** How far to the right each has to be a moment before (0), now (1) and a moment after (2). */
  function sway(k: 0 | 1 | 2): boolean {
    const dt = (k - 1) * H; let any = false;
    for (const r of near) {
      const s = r.s + r.vs * dt; let free = 1;
      for (let i = 0; i < many; i++) { const g = coming[i].s + coming[i].v * dt - s; if (g < SEES && g > -BACK) free *= g > 0 ? smooth(READY, SEES, g) : smooth(PAST, BACK, -g); }
      // cars stay away from the grid as long as somebody stands on it
      r.by[k] = free < 1 ? (1 - free) * smooth(track.start + 5, track.start + 45, s) * soft(r.limit - r.d - r.vd * dt, 0.25) : 0; any ||= r.by[k] > 0;
    }
    // from left to right: who goes aside takes those beside him along, whoever rides right beside him all the way, others less, and not the one who only follows
    if (any) for (let i = 0; i < near.length; i++) if (near[i].by[k]) for (let j = i + 1; j < near.length; j++) {
      const p = near[i], r = near[j], along = Math.abs(p.s - r.s + (p.vs - r.vs) * dt); if (along > 3.4) continue; const across = r.d - p.d + (r.vd - p.vd) * dt; if (across < 0.1 || across > 2.2) continue;
      const share = p.by[k] * (1 - smooth(1.8, 3.4, along)) * smooth(0.1, 0.95, across) * (1 - smooth(0.95, 2.2, across)), room = r.wide - 0.8 - r.d - r.vd * dt - r.by[k];
      r.by[k] += Math.min(soft(share - r.by[k], Math.min(0.15, share / 2)), Math.max(0, room));
    }
    return any;
  }
  /** Rivals and aliens go aside for cars: moves the states to where they are at race clock `ms`. */
  function give(list: readonly RiderNetState[], ms: number): void {
    let first = Infinity, last = -Infinity; many = near.length = 0; for (const o of list) { first = Math.min(first, o.s); last = Math.max(last, o.s); }
    for (let i = 0; i < cars.count; i++) {
      const s = cars.where(i, ms); if (s < 0 || s < first - BACK - 5 || s > last + SEES + 5) continue;
      const next = cars.where(i, ms + H * 1000), c = coming[many] ??= { s: 0, v: 0 }; c.s = s; c.v = next < 0 ? -8 : (next - s) / H; many++;
    }
    if (!many) return;
    for (let j = 0; j < list.length; j++) {
      const o = list[j]; let met = false; for (let i = 0; i < many; i++) { const g = coming[i].s - o.s; met ||= g < SEES + 5 && g > -BACK - 5; } if (!met || o.flags & RiderFlags.Gone) continue;
      const r = field[j] ??= { o, s: 0, d: 0, vs: 0, vd: 0, limit: 0, x: 0, z: 0, bend: 0, bank: 0, wide: 0, by: [0, 0, 0] }; track.at(o.s, road); const l = 1 / Math.hypot(road.tx, road.tz), left = Math.max(0, -road.kappa);
      r.o = o; r.x = road.tx * l; r.z = road.tz * l; r.bend = road.kappa; r.bank = Math.tan(road.bank); r.wide = road.hwr;
      r.s = o.s; r.d = (o.z - road.z) * r.x - (o.x - road.x) * r.z; r.vs = (o.vx * r.x + o.vz * r.z) / (1 - road.kappa * r.d); r.vd = o.vz * r.x - o.vx * r.z;
      // beside a car: its lane, what it wanders in it, its mirrors, nose and tail, which stick out of the lane in a left bend, then his arms and some air
      r.limit = CAR.lane - (road.hwl - 3.9) * 0.4 + 0.12 + WIDE + LONG * LONG * left / (2 - 2 * left) + ARMS[aliens ? 1 : 0] + AIR;
      let i = near.length; while (i > 0 && near[i - 1].d > r.d) i--; near.splice(i, 0, r);
    }
    const a = sway(0), b = sway(1), c = sway(2); if (!a && !b && !c) return;
    for (const { o, s, d, x, z, bend, bank, by } of near) { const [was, to, soon] = by, rate = (soon - was) / (2 * H); if (to || rate) stray(o, s, d, x, z, bend, bank, to, rate, (soon - 2 * to + was) / (H * H)); }
  }
  /** Moves somebody `to` metres to the right of his line at (s, d), where the road goes along (x, z): he does it at `rate` m/s, leaning into it for `push` m/s2. */
  function stray(o: RiderNetState, s: number, d: number, x: number, z: number, bend: number, bank: number, to: number, rate: number, push: number): void {
    const v = o.vx * x + o.vz * z, more = v * ((1 - bend * (d + to)) / (1 - bend * d) - 1);
    o.x -= z * to; o.z += x * to; o.y += track.surfaceY(s, d + to) - track.surfaceY(s, d); o.vx += more * x - z * rate; o.vz += more * z + x * rate; o.vy -= bank * rate;
    o.yaw = wrap(o.yaw - Math.atan2(rate, Math.max(4, Math.abs(v)))); o.lean = clamp(o.lean + clamp(push / (T.overAsk * T.gripRoad * G), -0.3, 0.3), -1, 1);
  }

  /* rivals and somebody who is down: they ride round him. Who lies where differs a little from screen to screen, so this is a thing of this client alone and may remember what it did */

  interface Round { who: string; side: number; was: number; by: number; v: number; push: number }
  const rounds: Round[] = [];
  /** How far rival `i`, who has already given way to cars, goes aside for those who are down: to be called once a step, then `rounded`. `own`: his own id. */
  function round(i: number, own: string, o: RiderNetState, down: readonly Lying[], ms: number, dt: number): void {
    const e = rounds[i] ??= { who: '', side: 1, was: 0, by: 0, v: 0, push: 0 }; let goal = 0, here = ''; e.was = e.by; if (!down.length && !e.by && !e.v) return;
    if (!(o.flags & (RiderFlags.Crashed | RiderFlags.Gone))) for (const b of down) {
      if (b.id === own || o.s < b.from - 50 || o.s > b.to + 50) continue;
      track.at(o.s, road); const l = 1 / Math.hypot(road.tx, road.tz), x = road.tx * l, z = road.tz * l, v = o.vx * x + o.vz * z, close = v - b.v, before = b.from - o.s - 0.8, after = o.s - b.to - 0.8; if (v < 1) continue;           // whoever stands there keeps standing
      // when they meet: he comes up to a body that is slowing down, or one that has been thrown overtakes him
      const t = before > 0 ? catchUp(before, close, b.v) : after > 0 ? (close < 0 && close * close > 2 * SLOWS * after ? (-close - Math.sqrt(close * close - 2 * SLOWS * after)) / SLOWS : Infinity) : 0;
      const ago = after > 0 ? after / Math.max(3, v) : before > 0 && close < 0 ? before / Math.max(3, -close) : Infinity, w = Math.max(1 - smooth(0.4, 1.8, t), 1 - smooth(0, 0.7, ago)); if (w <= 0) continue;
      // both go on sideways until then
      const k = 0.7 * Math.min(0.8, t), d = (o.z - road.z) * x - (o.x - road.x) * z + (o.vz * x - o.vx * z) * k, u = clamp(b.u * k, -1, 1), least = 0.7 - road.hwl, most = road.hwr - 0.2, right = b.right + u + ROUND, left = b.left + u - ROUND;
      if (e.who !== b.id) {
        // the shorter way that has room, and not in front of a car
        let free = left >= least; for (let j = 0; j < cars.count && free && left < CAR.lane + WIDE + 0.5; j++) { const c = cars.where(j, ms + Math.min(2, t) * 1000); if (c >= 0 && Math.abs(c - (b.from + b.to) / 2) < 16) free = false; }
        const r = Math.max(0, right - d) + (right <= most ? 0 : 9), q = Math.max(0, d - left) + (free ? 0 : 9); e.who = b.id; e.side = r <= q ? 1 : -1;
      }
      here = b.id; const by = w * (clamp(d + (e.side > 0 ? Math.max(0, right - d) : Math.min(0, left - d)), Math.min(d, least), Math.max(d, most)) - d); if (Math.abs(by) > Math.abs(goal)) goal = by;
    }
    // toward it as fast as a rider can, and no faster near the end than he can stop
    if (!here) e.who = ''; const left = goal - e.by, want = clamp(left * 5, -SWERVE, SWERVE); e.push = clamp((want - e.v) * 12, -14, 14); e.v += e.push * dt; e.by += e.v * dt; if (!goal && Math.abs(e.by) < 1e-3 && Math.abs(e.v) < 1e-2) e.by = e.v = e.push = 0;
  }
  /** Moves a rival to where he passes, f = 0..1 between the last two steps. */
  function rounded(i: number, o: RiderNetState, f: number): void {
    const e = rounds[i]; if (!e || (!e.by && !e.was) || o.flags & RiderFlags.Gone) return; track.at(o.s, road); const l = 1 / Math.hypot(road.tx, road.tz), x = road.tx * l, z = road.tz * l;
    stray(o, o.s, (o.z - road.z) * x - (o.x - road.x) * z, x, z, road.kappa, Math.tan(road.bank), lerp(e.was, e.by, f), e.v, e.push);
  }

  /* the own rider */

  const mine = newShape(who);
  /** Tells how he rides, once every step: the three below go by how he is drawn, and that comes a little later. */
  function ride(o: Pose, dt: number): void { follow(mine, o, dt); }
  /** Somebody who cannot be hit goes aside in time: speed toward the car's left in m/s, 0 when it passes him, or he passes over it. */
  function flee(c: CarView, o: RiderState, gear: GearId): number {
    look(c); stand(o, gear, mine); meets(c, mid.x, mid.z, o.s, o.d, o.vx, o.vy, o.vz);
    const far = rel.z - LONG - 0.6, t = Math.max(0, far / rel.v); if (rel.v < 1 || rel.z < -LONG - 0.6 || t > 0.9) return 0;
    if (!o.grounded && o.y - track.surfaceY(o.s, o.d) + (o.vy - ax[7] * c.speed) * t > TALL + 0.1) return 0;
    const side = rel.x > -0.4 ? 1 : -1, need = WIDE + reach(-side) + 0.06 - side * rel.x; return need > 0 ? side * Math.min(9, need / Math.max(0.05, t - 0.06)) : 0;
  }
  /** What is still in the car then it pushes out at once: aside, and as long as he is in front of it also ahead of it. Metres in the world, or null. */
  function shove(c: CarView, o: RiderState, gear: GearId): { x: number; z: number } | null {
    look(c); stand(o, gear, mine); if (!touches()) return null;
    const side = mid.x > -0.4 ? 1 : -1, end = mid.z >= 0 ? 1 : -1, lap = apart(side), back = lap > 0.2 ? before(end) : 0, step = (back > 0 && back < 1 ? 0.2 : lap) * side / Math.hypot(ax[0], ax[2]);
    move.x = ax[0] * step; move.z = ax[2] * step; if (back > 0 && back < 1) { move.x += ax[6] * end * back; move.z += ax[8] * end * back; } return move;
  }
  /** Does somebody who rides, or flies over it, touch car c? */
  function meet(c: CarView, o: Pose, gear: GearId): Hit | null {
    look(c); stand(o, gear, mine); if (!touches()) return null;
    const side = mid.x >= 0 ? 1 : -1, end = mid.z >= 0 ? 1 : -1, a = (hit.lap = apart(side)) < EDGE ? 0 : 6, l = (a ? end : side) / Math.hypot(ax[a], ax[a + 2]);
    hit.nx = ax[a] * l; hit.nz = ax[a + 2] * l; hit.depth = a ? before(end) : hit.lap; return hit;
  }

  /* other players: only drawn differently, everything else goes by what they say */
  interface Shown { state: RiderNetState; shape: Shape; ms: number; car: number; side: number; off: number }
  const shown = new Map<string, Shown>();
  /** Another player as he is drawn at race clock `ms`. The network may still show him riding on into a car that he has just hit on his own screen: until his fall arrives he is beside it. */
  function beside(id: string, o: RiderNetState, gear: GearId, ms: number, who = 0): RiderNetState {
    let e = shown.get(id), off = 0, placed = false; const down = (o.flags & RiderFlags.Crashed) !== 0, up = (o.flags & RiderFlags.Airborne) !== 0;
    if (e) follow(e.shape, o, clamp(ms - e.ms, 0, 1000) / 1000); else shown.set(id, e = { state: { ...o }, shape: follow(newShape(who), o), ms, car: -1, side: 1, off: 0 }); e.ms = ms;
    const place = () => { if (!placed) { placed = true; track.projectTo(o.x, o.z, o.s, at); track.at(at.s, road); } };
    for (let i = 0; i < seen.count; i++) {
      const s = seen.where(i, ms); if (s < 0 || Math.abs(s - o.s) > 45 || !seen.pose(i, ms, car)) continue;
      place(); look(car); stand(o, gear, e.shape); meets(car, mid.x, mid.z, at.s, at.d, o.vx, o.vy, o.vz);
      // whoever flies over it stays where he is, and goes aside while he comes down beside it
      const v = Math.max(2, rel.v), t = (rel.z - LONG - 0.6) / v, w = due(t, (-rel.z - LONG - 0.6) / v, 0.5, 0.45) * (up ? 1 - smooth(TALL, TALL + 1, mid.y) : 1); if (w <= 0) { if (e.car === i) e.car = -1; continue; }
      // he keeps to the side he has chosen, unless he is all at once clear of the car on the other one
      if (e.car !== i || e.side * rel.x < -WIDE - 0.7) { e.car = i; e.side = rel.x + (o.vz * road.tx - o.vx * road.tz) * Math.max(0, t) > -0.4 ? 1 : -1; }
      off += e.side * w * soft(WIDE + lerp(reach(-e.side), 0.9, e.shape.down) + 0.05 - e.side * rel.x, 0.12);
    }
    // whoever lies there has been pushed aside for good
    if (down) { if (Math.abs(off) < Math.abs(e.off)) off = e.off; else e.off = off; } else e.off = 0;
    if (Math.abs(off) < 1e-3) return o;
    place(); const l = 1 / Math.hypot(road.tx, road.tz), far = track.halfWidth(at.s, off) + 0.6, to = off > 0 ? Math.max(at.d, Math.min(at.d + off, far)) : Math.min(at.d, Math.max(at.d + off, -far));
    const q = Object.assign(e.state, o), by = to - at.d; q.x -= road.tz * l * by; q.z += road.tx * l * by; q.y += track.surfaceY(at.s, to) - track.surfaceY(at.s, at.d); return q;
  }
  return { give, round, rounded, calm: (): void => { rounds.length = 0; }, ride, flee, shove, meet, beside };
}

/* ---------- the camera ---------- */

/** A lens keeps this far from a car: nearer than that the picture is cut open. */
const GLASS = 0.38;
/** Whom a camera is with. */
export type Followed = Pick<RiderNetState, 'x' | 'y' | 'z' | 'vx' | 'vz' | 's' | 'flags'>;
export interface Lens {
  /** Where the lens at (x, y, z) has to go because of cars, metres in the world: aside before one is there, and back when it has gone. It passes a car on the side of the rider `r` whom
   *  it follows. `dt`: seconds since the last picture, a long time after a cut. */
  aside(ms: number, dt: number, r: Followed, x: number, y: number, z: number): { x: number; z: number };
  /** In how many seconds a car drives through a lens that stays where it is, or hides what it looks at, (tx, ty, tz). Infinity: none within the next two. */
  trouble(ms: number, s: number, x: number, y: number, z: number, tx: number, ty: number, tz: number): number;
}
export function createLens(track: Road, cars: Passing): Lens {
  const car = newCar(), road = newSample(), at: RoadPos = { s: 0, d: 0 }, by = { x: 0, z: 0 }, sides = new Map<number, number>(); let off = 0, pace = 0;
  return {
    aside(ms, dt, r, x, y, z) {
      const lies = (r.flags & RiderFlags.Crashed) !== 0; let want = 0, least = -Infinity, most = Infinity, placed = false, his = 0, swing = 0, high = 0;
      for (let i = 0; i < cars.count; i++) {
        const c = cars.where(i, ms); if (c < 0 || Math.abs(c - r.s) > 60 || !cars.pose(i, ms, car)) { sides.delete(i); continue; }
        if (!placed) {
          placed = true; track.projectTo(r.x, r.z, r.s, at); track.at(at.s, road); his = at.d; swing = r.vz * road.tx - r.vx * road.tz;
          track.projectTo(x, z, r.s, at); track.at(at.s, road); high = smooth(TALL + 0.1, TALL + 0.6, y - track.surfaceY(at.s, at.d));
        }
        look(car); const e = into(x, y, z); meets(car, e.x, e.z, at.s, at.d, r.vx, 0, r.vz);
        const v = Math.max(3, rel.v), t = (rel.z - LONG - 0.2) / v, w = due(t - 0.16, (-rel.z - LONG - 0.2) / v, 0.8, 0.7); if (w <= 0) { sides.delete(i); continue; }
        // past the car on the side of the rider, or to which he is being thrown: on the other one the car would drive between them. If he changes his mind in time, the lens goes with him; when the car
        // is as good as there, it stays on the side where it is, and crosses over to somebody who lies there after the car has passed
        const late = t < (lies ? 0.12 : 0.2), right = rel.x, he = lies && late ? right : his - car.d + swing * clamp(t, 0, lies ? 0.6 : 1), over = Math.abs(rel.z) - LONG - 0.3, here = over < 2.5 && high < 0.5; let side = sides.get(i);
        if (side === undefined || (!late && he * side < -0.3)) side = he > -0.3 ? 1 : -1; if (here && (right + off) * side < 0) side = -side; sides.set(i, side);
        want += side * w * (1 - high) * soft(WIDE + GLASS - side * right, 0.15);
        const steel = WIDE + GLASS - 0.12 - 0.45 * Math.max(0, over); if (here && side > 0) least = Math.max(least, steel - right); if (here && side < 0) most = Math.min(most, -steel - right);
      }
      // a damped spring, and never into the steel or the wedge of air before and behind it, however late it is
      if (dt < 0.2) { const e = off - want, c = (pace + 14 * e) * dt, f = Math.exp(-14 * dt); off = want + (e + c) * f; pace = (pace - 14 * c) * f; } else { off = want; pace = 0; }
      if (off < least) { off = least; pace = Math.max(0, pace); } if (off > most) { off = most; pace = Math.min(0, pace); }
      if (Math.abs(off) < 1e-4) { by.x = by.z = 0; return by; }
      if (!placed) { track.projectTo(x, z, r.s, at); track.at(at.s, road); } const l = off / Math.hypot(road.tx, road.tz); by.x = -road.tz * l; by.z = road.tx * l; return by;
    },
    trouble(ms, s, x, y, z, tx, ty, tz) {
      let first = Infinity;
      for (let i = 0; i < cars.count; i++) {
        const c = cars.where(i, ms); if (c < s - 12 || c > s + 45 || c < 0) continue;
        for (let t = 0; t < 2.1 && t < first && cars.pose(i, ms + t * 1000, car); t += 0.2) {
          look(car); const q = into(x, y, z); if (Math.abs(q.z) < LONG + 0.5 && Math.abs(q.x) < WIDE + GLASS && q.y < TALL + 0.3) first = t;
          for (let f = 1; f < 6 && t < first; f++) { const g = f / 6, e = into(lerp(x, tx, g), lerp(y, ty, g), lerp(z, tz, g)); if (skin(kind, e.x, e.y, e.z) < 0.1) first = t; }
        }
      }
      return first;
    },
  };
}
