/** Everybody who is down: the own rider, other players, aliens whose boards blew up. Each of them has a body of his own (fall.ts) that begins in the pose in which he was drawn a moment ago and falls
 *  on the same road, among the same things and the same cars. This file says who that is, how each kind of fall begins, and what is heard of it. */
import type { CrashCause, GameEvent, Ground } from './types.ts';
import { PLAN, deckOf, newPose, standing, type P3, type Plan, type Pose, type Touch } from './body.ts';
import { createFall, type Fall } from './fall.ts';
import type { Passing } from './manners.ts';
import { hash, wrap } from './math.ts';
import { roadPlace, type Things } from './place.ts';
import { Gear, type GearId } from './roster.ts';
import { boxShapes, type Shapes } from './shapes.ts';
import type { Road } from './track.ts';
import { createTraffic, newCar } from './traffic.ts';

/** How somebody is drawn right now: his measures, where all his parts, his board and every ball of him are, and the place and heading that picture was made for. The engine gives it (Riders.figure). */
export interface Figure { plan: Plan; at: Pose; balls: Float64Array; x: number; y: number; z: number; yaw: number }
/** Asks for the figure of somebody ('me', a player, 'bot<i>'); null when nobody draws him, then he falls out of a plain stand. */
export type Drawn = (id: string) => Figure | null;
/** Who falls, and where on the road he stands at that moment. */
export interface Faller { who: number; gear: GearId; x: number; y: number; z: number; yaw: number; board: number; s: number }
/** With what a fall begins: speed and spin of the body, and of the board where that does something else. World, m/s and rad/s. */
export interface Blow { v: P3; spin?: P3; board?: { v: P3; spin?: P3 } }
/** Somebody who is down. `pose`: his thirteen parts and his board for the picture of this moment. */
export interface Down { readonly id: string; readonly fall: Fall; readonly pose: Pose; readonly gear: GearId; /** When this fall began, race clock in ms. */ since: number; /** Until when no more noise of the same kind. */ quiet: Float64Array }

export type Falls = ReturnType<typeof createFalls>;
let boxes: Shapes | null = null;

export function createFalls(track: Road, ground: Ground, hazards: Things, o: { cars?: Passing | null; shapes?: Shapes; figure?: Drawn } = {}) {
  type Body = { fall: Fall; place: ReturnType<typeof roadPlace> };
  const spare = new Map<Plan, Body[]>(), used = new Map<Down, Body>(), all = new Map<string, Down>();
  function end(id: string): void { const d = all.get(id); if (!d) return; all.delete(id); const b = used.get(d)!; used.delete(d); const l = spare.get(b.fall.body.plan); if (l) l.push(b); else spare.set(b.fall.body.plan, [b]); }
  return {
    /** The fall of somebody who is down. */
    of: (id: string): Down | null => all.get(id) ?? null, all: (): IterableIterator<Down> => all.values(), end, clear(): void { for (const id of [...all.keys()]) end(id); },
    begin(id: string, f: Faller, ms: number, blow: Blow): Down {
      end(id); const seen = o.figure?.(id) ?? null, plan = seen?.plan ?? PLAN, deck = deckOf(f.gear, f.who), l = spare.get(plan), k = l ? l.findIndex(b => b.fall.body.deck === deck) : -1; let b = k < 0 ? null : l!.splice(k, 1)[0];
      if (!b) { const place = roadPlace(track, ground, hazards, o.cars ?? null, f.s); b = { place, fall: createFall(plan, deck, place, o.shapes ?? (boxes ??= boxShapes())) }; }
      b.place.s = f.s; const seed = Math.floor(ms) + hash(id.length * 31 + (id.charCodeAt(id.length - 1) || 0), 5) * 1e6 | 0, start = seen ? carried(seen, f) : stood(f);
      b.fall.start({ ...start, ms, v: blow.v, spin: blow.spin, board: blow.board, seed }); const d: Down = { id, fall: b.fall, pose: b.fall.pose(1, newPose()), gear: f.gear, since: ms, quiet: new Float64Array(5).fill(-1e9) }; all.set(id, d); used.set(d, b); return d;
    },
    /** Everybody's pose between the last two steps, f = 0..1. */
    show(f: number): void { for (const d of all.values()) d.fall.pose(f, d.pose); },
  };
}

/** Code that a browser has never run is slow: the first hit of a fresh page stood still for two pictures. So a few people are run over beforehand where nobody sees them. Every call of next() goes on by
 *  about a millisecond; in the end it says how many of them a car has hit. Each of them gets a new body: code that has only ever seen one is made for that one, and thrown away at the next. */
export function* rehearse(track: Road, ground: Ground, hazards: Things, shapes: Shapes, times = 12): Generator<void, number> {
  const cars = createTraffic(track, 7, 2), car = newCar(); let hits = 0;
  for (let n = 0, ms = 30000; n < times && ms < 3e5; ms += 900) {
    const i = n * 5 % cars.count, at = cars.where(i, ms), s = at - shapes.wagon.max[2] - 0.8; if (at < 100 || at > track.length - 100 || !cars.pose(i, ms, car)) continue; const p = track.at(s), l = Math.hypot(p.tx, p.tz), d = car.d + 0.6 * hash(n, 3) - 0.3, v = 9 + n;
    const falls = createFalls(track, ground, hazards, { cars, shapes }), { fall } = falls.begin('dry', { who: 0, gear: 0, x: p.x - p.tz / l * d, y: track.surfaceY(s, d), z: p.z + p.tx / l * d, yaw: Math.atan2(p.tx, p.tz), board: 0, s }, ms, { v: [p.tx * v, p.ty * v, p.tz * v] }); n++; yield;
    let hit = false; for (let k = 1; k <= 60; k++) { fall.step(ms + k * 1000 / 120); if (fall.hit) hit = true; falls.show(0.5); yield; } if (hit) hits++;
  }
  return hits;
}

/** The pose of the last picture, moved to where he is now and turned as he has turned since. */
function carried(p: Figure, f: Faller): { at: Pose; balls: Float64Array } {
  const a = wrap(f.yaw - p.yaw), c = Math.cos(a), s = Math.sin(a), h = Math.sin(a / 2), w = Math.cos(a / 2), at: Pose = { p: p.at.p.slice(), q: p.at.q.slice(), tail: p.at.tail?.slice() }, balls = p.balls.slice(), dy = f.y - p.y;
  for (const l of at.tail ? [at.p, balls, at.tail] : [at.p, balls]) for (let i = 0; i < l.length; i += 3) { const x = l[i] - p.x, z = l[i + 2] - p.z; l[i] = f.x + c * x + s * z; l[i + 1] += dy; l[i + 2] = f.z - s * x + c * z; }
  for (let i = 0; i < at.q.length; i += 4) { const x = at.q[i], y = at.q[i + 1], z = at.q[i + 2], q = at.q[i + 3]; at.q[i] = w * x + h * z; at.q[i + 1] = w * y + h * q; at.q[i + 2] = w * z - h * x; at.q[i + 3] = w * q - h * y; }
  return { at, balls };
}
/** Somebody whom nobody draws: upright on what he rides, chest to the right of it as on a board, or ahead on shoes. */
function stood(f: Faller): { at: Pose } {
  const shoes = f.gear === Gear.Shoes, turn = (a: number) => [0, Math.sin(a / 2), 0, Math.cos(a / 2)], way = f.yaw + (shoes ? 0 : f.board), at = standing(PLAN, f.x, f.y, f.z, turn(shoes ? way : way - Math.PI / 2), shoes ? 0.02 : f.gear === Gear.Hover ? 0.34 : 0.113);
  at.q.set(turn(way), at.q.length - 4); return { at };
}

/** What throws somebody besides the thing he runs into, which does its part by itself. `v`: his speed; (nx, nz): the way out of what he hit, or the way he was pushed; `n`: any number, the same for everybody. */
export function blowOf(cause: CrashCause, v: P3, nx: number, nz: number, n: number): Blow {
  const [vx, vy, vz] = v, l = Math.hypot(vx, vz), fx = l > 0.5 ? vx / l : nx, fz = l > 0.5 ? vz / l : nz, rnd = (k: number) => hash(k, n) * 2 - 1, pace = Math.min(1, l / 18);
  /** Head over heels the way he goes, a roll to his right, and what is added to his speed: ahead by the share `keep`, up, to his right. */
  const go = (keep: number, up: number, right: number, over: number, roll: number, board?: Blow['board']): Blow =>
    ({ v: [vx * keep - fz * right, vy + up, vz * keep + fx * right], spin: [fz * over + fx * roll, 0.5 * rnd(1), -fx * over + fz * roll], board });
  const left = (keep: number, up: number, right: number, spin: number) => ({ v: [vx * keep - fz * right, vy + up, vz * keep + fx * right] as P3, spin: [fz * spin * 0.6 + fx * spin * rnd(2), spin * rnd(3), -fx * spin * 0.6 + fz * spin * rnd(2)] as P3 });
  const side = Math.sign(nz * fx - nx * fz) || 1;
  switch (cause) {
    // the wheels stick in soft ground, and he goes on over them
    case 'bend': case 'offroad': return go(0.92, 1.1 + 0.9 * pace, 0.5 * rnd(4), 2.2 + 1.6 * pace, 0.6 * rnd(5), left(0.45, 0.8, 0.6 * rnd(6), 3));
    // the wheels bite while the board stands across: it stops, he is flung over the high side
    case 'highside': return go(0.96, 2.1 + 1.3 * pace, 0.8 * rnd(4), 3.6 + 1.6 * pace, 1.2 * rnd(5), left(0.6, 1.6, 1.4 * rnd(6), 7));
    case 'shove': return go(0.95, 0.9, 2.4 * side, 0.8, 2.2 * side, left(1, 0.2, -0.8 * side, 1.5));
    case 'rider': return go(0.9, 1 + 0.6 * pace, 1.3 * side, 2 + pace, 0.9 * side, left(0.75, 0.5, 0.8 * rnd(6), 3));
    // blown up from below
    case 'rocket': return go(0.8, 5.6 + 0.6 * rnd(7), 1.8 * rnd(4), 3.4 + rnd(5), 2.4 * rnd(6), left(0.7, 7, 3 * rnd(8), 9));
    case 'plasma': case 'beam': return go(0.88, 1.7, 0.9 * rnd(4), 2.4, 1.2 * rnd(5), left(0.8, 0.8, rnd(6), 4));
    // steel, stone and wood do it themselves
    default: return { v };
  }
}

/** The same for somebody of whom only his speed after the blow is known: the higher he flies the more he turns over the way he goes, and his board stays behind. */
export function toldBlow(v: P3, n: number): Blow {
  const [vx, vy, vz] = v, l = Math.hypot(vx, vz) || 1, up = Math.max(0, vy), over = 0.8 + 0.6 * Math.min(up, 7), r = (k: number) => hash(k, n) * 2 - 1;
  return { v, spin: [vz / l * over + 1.2 * r(1), 0.8 * r(2), -vx / l * over + 1.2 * r(3)], board: { v: [vx * 0.55 + r(4), Math.min(vy * 0.25, 1.6), vz * 0.55 + r(5)], spin: [5 * r(6), 4 * r(7), 5 * r(8)] } };
}

/* ---------- what is heard ---------- */

/** What a body or a board runs into, for the noise it makes. */
export type Against = 'ground' | 'soft' | 'steel' | 'stone' | 'wood' | 'rock' | 'car';
const against = (t: Touch, soft: boolean): Against => (t.on === 'ground' ? (soft ? 'soft' : 'ground') : t.on === 'car' ? 'car' : t.on === 'fence' ? t.fence ?? 'steel' : t.thing?.car ? 'car' : t.thing?.stuff ?? 'rock');
/** Seconds between two noises of one body, and between two of its scraping. */
const AGAIN = 0.07, RASP = 0.2;

/** Tells what somebody hit in the last step, and that he or his board scrapes along something. */
export function tell(d: Down, ms: number, emit: (e: GameEvent) => void): void {
  const { fall, id, quiet } = d, soft = fall.body.place.surface === 'gravel' || fall.body.place.surface === 'grass'; let body: Touch | null = null, board: Touch | null = null;
  for (const t of fall.touches) if (t.part < 13) { if (!body || t.hard > body.hard) body = t; } else if (!board || t.hard > board.hard) board = t;
  for (const [k, t] of [body, board].entries()) {
    if (!t || t.hard < 1.3 || ms < quiet[k]) continue; quiet[k] = ms + AGAIN * 1000; emit({ type: 'thud', id, board: k === 1, on: against(t, soft), hard: t.hard, x: t.x, y: t.y, z: t.z });
  }
  for (let k = 0; k < 2; k++) {
    const s = fall.scrape[k]; if (s.slip < 1.5 || ms < quiet[2 + k]) continue; quiet[2 + k] = ms + RASP * 1000;
    emit({ type: 'rasp', id, board: k === 1, on: s.on === 'car' ? 'car' : s.on === 'fence' ? fall.body.place.fences[0]?.stuff ?? 'steel' : s.on === 'thing' ? 'rock' : soft ? 'soft' : 'ground', slip: s.slip, x: s.x, y: s.y, z: s.z });
  }
  if (fall.hit && ms >= quiet[4]) { quiet[4] = ms + 500; const { car, hard, x, y, z } = fall.hit; emit({ type: 'thrown', id, carId: car + 1, hard, x, y, z }); }
}
