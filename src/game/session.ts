/** One run down the road: the local rider in fixed steps, rivals and cars as functions of the race clock, contact between them, points. */
import { RiderFlags, type RiderNetState } from '../net/types.ts';
import type { BotView, CarView, Controls, CrashCause, GameEvent, Ground, Obstacle, OtherRider, RiderState, Session, SessionOptions, Track } from './types.ts';
import { clamp, clamp01, lerp, smooth, wrap } from './math.ts';
import { createArena, type Presses } from './arena.ts';
import { createBots, newNetState } from './bots.ts';
import { MIDDLE } from './fall.ts';
import { blowOf, createFalls, tell, toldBlow, type Down } from './fallen.ts';
import { createManners, type Lying, type Passing } from './manners.ts';
import { createHazards, type Hazards } from './obstacles.ts';
import { blankRider, createRider } from './rider.ts';
import { characterOf, gearFor, type GearId } from './roster.ts';
import { gridSpot, parkSpot } from './spots.ts';
import { asRoad, newSample } from './track.ts';
import { CAR, createTraffic, newCar } from './traffic.ts';
import { DT, G, STEP_MS, T, tuneOf } from './tuning.ts';

/** 'section' events also carry the bonus for having ridden the section before without a mistake, 0 if there was one. */
export type SectionEvent = Extract<GameEvent, { type: 'section' }> & { points: number };
/** What the display needs beyond the contract. */
export interface SessionPlus extends Session {
  /** The slide that is going on: length so far, and what linked slides multiply the points by. Metres are 0 when the wheels roll. */
  readonly slide: { readonly metres: number; readonly link: number };
  /** When rival i will cross the line at its present pace, for a results list shown before everybody is down. */
  expectedFinish(i: number): number;
  /** Rival clock (ms) at which rival i passes s. */
  rivalClockAt(i: number, s: number): number;
  /** Race clock at which another player says to have crossed the line. */
  finishes(id: string, ms: number): void;
  /** More of the land has become solid. False while the rider stands in the middle of something new: ask again a moment later. */
  solids(h: Hazards): boolean;
  /** Fills the skill as so many style points would, for tests and tools. */
  charge(points: number): void;
  /** Where every car is at any time, as far as it is in this client's picture. */
  readonly traffic: Passing;
  /** Another player as he is drawn: never inside a car, whatever the network says, and where his body is while he is down. */
  beside(o: OtherRider, gear: GearId): RiderNetState;
  /** The body of somebody who falls or lies there, 'me', a player or a rival, in the pose of this picture; null while he rides. */
  fallen(id: string): Down | null;
  /** Puts the rider somewhere at once, riding at `v` m/s and `turn` rad off the way the road goes, for tools. */
  put(s: number, d: number, v: number, turn?: number): void;
  /** Throws him off for this reason, for tools. */
  trip(cause: CrashCause): void;
}

/** What is known about each other rider over time: who is ahead, how long we sat in the slipstream, last contact. */
interface Rel { lead: number; shelter: number; paid: number; hit: number; done: number; /** Race clock of his latest news, and when it came. */ news: number; heard: number }
const newRel = (): Rel => ({ lead: 0, shelter: 0, paid: -1e9, hit: -1e9, done: -1, news: -1, heard: -1e9 });

const BODIES = 0.72;                                           // two riders touch at this distance
/** Farther than this from the own rider nobody gets a body of his own, m, and farther than the second one it is reckoned with half the care. */
const SEEN = 250, NEAR = 60;
/** How long a rival who is out lies there before he is gone, ms, and how late his fall may begin. */
const LIES = 4000, LATE = 300;
/** So long after the last news of somebody who is down his body still goes where they say he is, ms. Then nobody knows any more, and it falls by itself. If he turns out to be farther away than this
 *  when they come again, m, he falls anew over there: a body is never dragged down the road. */
const HUSH = 250, APART = 4;
/** After hitting somebody the driver needs so long until he blows his horn, ms. */
const SHOCK = 320;
const UNTOUCHED = RiderFlags.Crashed | RiderFlags.Struck | RiderFlags.Ghost | RiderFlags.Gone, PRESSES = ['skill', 'shove', 'fire'] as const;
const IDLE: Controls = { steer: 0, tuck: false, brake: false, slide: false };

export function createSession(given: Track, ground: Ground, obstacles: Obstacle[] | Hazards, opt: SessionOptions): SessionPlus {
  const track = asRoad(given); let solid = 'near' in obstacles ? obstacles : createHazards(obstacles);
  const rivals = createBots(track, opt.seed, opt.bots, opt.mode === 1), traffic = createTraffic(track, opt.seed, opt.traffic), bots = rivals.views;
  // rivals hold the front of the grid, people line up behind them: no client needs to know how many people there are
  const slot = bots.length + Math.max(0, opt.gridIndex), startMs = Math.max(0, opt.lateMs ?? 0);

  const aliens = opt.mode === 1, events: GameEvent[] = [], emit = (e: GameEvent) => { events.push(e); if (e.type === 'thrown') { const c = cars[e.carId - 1]; if (c) c.shock = n * STEP_MS + SHOCK; } }, gear = gearFor(opt.who ?? 0, opt.gear ?? 0);
  const seen: Passing = { count: traffic.count, where: (i, ms) => (unseen(i, ms) ? -1 : traffic.where(i, ms)), pose: (i, ms, o) => !unseen(i, ms) && traffic.pose(i, ms, o) };
  const manners = createManners(track, traffic, aliens, seen, opt.who), about = { near: (x: number, z: number) => solid.near(x, z) }, falls = createFalls(track, ground, about, { cars: seen, shapes: opt.shapes, figure: opt.figure });
  const q = {
    clock: 0, score: 0, top: 0, chain: 0, chainT: -1e9, started: false, clean: true, section: -1,
    rate: 1, honk: 0,
  };
  /** The rivals' own clocks at the last two steps: the race clock, minus what hits cost them, plus what solo play leans. */
  const own = new Float64Array(bots.length), ownWas = new Float64Array(bots.length), lean = new Float64Array(bots.length);
  let finished: number | null = null;
  let n = Number.NaN;                                          // steps done: the live state belongs to n * STEP_MS

  const slide = { metres: 0, link: 1 };
  /** Points for riding well. They also charge the skill. */
  const style = (points: number) => { q.score += points; arena.charge(points); };
  const rider = createRider(track, ground, { ...about, hit: (x, y, z, r) => solid.hit(x, y, z, r) }, clamp01(opt.assist), {
    emit(e) {
      if (e.type === 'crash') { q.clean = false; q.chain = 0; } else if (e.type === 'reset') falls.end('me');
      emit(e);
    },
    slideEnd(metres, angle, clean) {
      const feet = metres * 3.281, now = n * STEP_MS;
      if (feet < 8) return;
      q.chain = clean && now - q.chainT < 1800 ? Math.min(4, q.chain + 1) : 0; q.chainT = now;
      const worth = (feet < 100 ? feet : 100 + (feet - 100) * 0.35) * (1.9 + 1.3 * clamp01((angle * 57.3 - 18) / 46)) * (1 + 0.5 * q.chain);
      const points = clean ? Math.round(worth / 5) * 5 : 0;
      style(points); emit({ type: 'slide_end', metres, points, clean });
    },
    air(seconds) {
      const points = seconds < 0.25 ? 0 : Math.round(seconds * 16) * 10;
      style(points); emit({ type: 'air', seconds, points });
    },
  }, tuneOf(characterOf(opt.who ?? 0).stats, gear), (st, ms, blow) => falls.begin('me', { who: opt.who ?? 0, gear, ...st }, ms, blow));
  const live = rider.st, prev = blankRider(), out = blankRider(), tumble = { cause: 'bend' as const, time: 0, speed: 0, x: 0, y: 0, z: 0, high: 0 };
  const near: RiderNetState[] = bots.map(newNetState), rel: Rel[] = bots.map(newRel), others = new Map<string, Rel>();
  const cars = Array.from({ length: traffic.count }, () => ({ ahead: 0, gap: 9, due: -1, horn: -1e9, shock: -1 }));
  const car = newCar(), spot = { s: 0, d: 0 }, road = newSample(), views = bots.map(b => b.state);
  let aside = 0;                                               // m/s at which he goes out of the way of a car just now

  const arena = createArena({
    track, ground, opt, rider, bots, near, lineOf: i => rivals.finishMs(i), lean: i => lean[i], emit, score(points) { q.score += points; },
    clear(s, d, v, now, seconds) {
      for (let i = 0; i < cars.length; i++) { const at = traffic.where(i, now); if (at < s - 6 || at > s + 6 + (v + 16) * seconds || !traffic.pose(i, now, car)) continue; if (Math.abs(d - car.d) < 1.65 && car.s - s < 4.5 + (v + car.speed) * seconds) return false; }
      return true;
    },
  });
  const press: Presses = { skill: false, shove: false, fire: false }, down: Presses = { ...press };
  let used = false;

  function toGrid(): void {
    if (used) arena.reset(); used = true; press.skill = press.shove = press.fire = false;
    const g = gridSpot(track, slot);
    rider.place(g.s, startMs > 0 ? Math.max(g.d, 0.6) : g.d, 0); aside = 0;                        // whoever comes late waits while cars drive past the grid again
    q.started = false; q.score = 0; q.top = 0; q.chain = 0; q.chainT = -1e9; q.clean = true; q.section = track.sectionAt(g.s).index; finished = null; slide.metres = 0; slide.link = 1;
    for (const r of rel) Object.assign(r, newRel());
    others.clear(); falls.clear(); manners.calm(); rider.forget();
    for (const c of cars) { c.ahead = 0; c.due = -1; c.horn = -1e9; c.shock = -1; }
    copy(prev, live);
  }

  /** First call, or the clock was set back for a new start. */
  function sync(clock: number): void {
    n = Math.floor(clock / STEP_MS); own.fill(n * STEP_MS); ownWas.fill(n * STEP_MS); lean.fill(0); q.rate = 1;
    for (const b of bots) b.finishMs = null;
    toGrid();
  }

  function advance(controls: Controls, people: readonly OtherRider[], clock: number): void {
    const now = (n + 1) * STEP_MS, was = live.s, ago = (now - clock) / 1000;
    for (let i = 0; i < bots.length; i++) {
      const f = arena.fates[i], hit = f.hits.length > 0, line = rivals.finishMs(i);
      if (opt.solo && now > 0) lean[i] += STEP_MS * (q.rate - 1) * (hit ? f.pace(now) : 1);                 // online nothing may add up: the clock itself
      const at = (hit ? f.own(now) : now) + lean[i]; ownWas[i] = own[i]; own[i] = at + arena.slip[i];
      rivals.at(i, at, near[i]); arena.mark(i, now, near[i]); bots[i].hp = f.hp(now);
      if (bots[i].finishMs === null && at >= line) bots[i].finishMs = hit ? f.when(line - lean[i]) : now - (at - line) / q.rate;
      if (now >= f.goneAt) blownOff(i, now - f.goneAt, now);
    }
    manners.give(near, now); const low = lowest(); for (let i = 0; i < near.length; i++) { manners.round(i, bots[i].id, near[i], low, now, DT); manners.rounded(i, near[i], 1); }
    for (let i = 0; i < people.length; i++) if (!people[i].bot) lying(people[i], now, ago);
    if (now <= startMs) { press.skill = press.shove = press.fire = false; return; }              // what was pressed while waiting is forgotten
    if (!q.started) { q.started = true; rider.start(); }

    arena.before(press, controls.steer, people, ago, now, finished); press.skill = press.shove = press.fire = false;

    // slipstream
    const fx = Math.sin(live.yaw), fz = Math.cos(live.yaw);
    let shelter = 0;
    if (!live.crash) {
      for (let i = 0; i < bots.length; i++) shelter = Math.max(shelter, shelterOf(near[i], rel[i], fx, fz, 0));
      for (let i = 0; i < people.length; i++) if (!people[i].bot) shelter = Math.max(shelter, shelterOf(people[i].state, relOf(people[i].id), fx, fz, ago));
    }
    rider.step(finished === null ? controls : IDLE, shelter, now);
    slide.metres = rider.q.metres; slide.link = 1 + 0.5 * (now - q.chainT < 1800 || slide.metres > 0 ? Math.min(4, q.chain + 1) : 0);
    if (live.surface === 'grass' || rider.q.railT > 0) q.clean = false;
    if (live.speed > q.top && !live.crash) q.top = live.speed;

    if (!live.crash) {
      const racing = finished === null;
      for (let i = 0; i < bots.length; i++) { bump(near[i], rel[i], 0, now, 1); if (racing) passing(near[i], rel[i], bots[i].id, bots[i].name, now); }
      for (let i = 0; i < people.length; i++) { const p = people[i]; if (p.bot) continue; const r = relOf(p.id); bump(p.state, r, ago, now, 0.5); if (racing) passing(p.state, r, p.id, p.name, now); }
      stumble(now);
    }
    for (let i = 0; i < people.length; i++) if (!people[i].bot && people[i].state.flags & RiderFlags.Finished) { const r = relOf(people[i].id); if (r.done < 0) r.done = now; }
    squeeze(now); roadUsers(now); arena.after(was, finished);
    if (opt.solo && n % 12 === 0) keepClose();

    // sections and the line
    const sec = track.sectionAt(live.s).index;
    if (sec !== q.section && !live.crash && finished === null && live.s > was) {
      const points = q.clean && q.section >= 0 && live.s > track.start + 120 ? 100 : 0;
      const e: SectionEvent = { type: 'section', name: track.sectionAt(live.s).name, index: sec, points };
      q.score += points; emit(e); q.section = sec; q.clean = true;
    }
    if (finished === null && live.s >= track.finish && !live.crash) {
      finished = now - STEP_MS * clamp01((live.s - track.finish) / Math.max(1e-6, live.s - was));
      const points = 250 + Math.max(0, Math.round((300 - finished / 1000)) * 10);
      q.score += points; emit({ type: 'finish', timeMs: finished, points });
      let before = 0; for (const r of others.values()) if (r.done >= 0) before++;
      const p = parkSpot(track, before, false); rider.parkAt(p.s, p.d);
    }
  }

  /** Another player who says that he is down falls here, too: out of the pose in which he was drawn, among the same cars, and led to where he says he is. What he said last counts, not what is
   *  drawn between two of his messages: that melts a wrong guess away, and a body does so by itself. */
  function lying(p: OtherRider, now: number, ago: number): void {
    const o = p.state, d = falls.of(p.id); if (!(o.flags & RiderFlags.Crashed)) { if (d) falls.end(p.id); return; }
    const far = Math.hypot(o.x - live.x, o.z - live.z), who = opt.whoOf?.(p.id) ?? 0, wears = opt.gearOf?.(p.id) ?? gearFor(who, 0), said = p.news && p.news.flags & RiderFlags.Crashed && Math.abs(now - p.news.t) < 600 ? p.news : o, { x, y, z, vx, vy, vz } = said;
    const r = relOf(p.id), fresh = !p.news || p.news.t !== r.news, hush = fresh && now - r.heard > HUSH, begin = (at: RiderNetState) => falls.begin(p.id, { who, gear: wears, ...manners.beside(p.id, at, wears, now, who) }, now, toldBlow([vx, vy, vz], Math.round(o.t)));
    if (fresh) { r.heard = now; r.news = p.news ? p.news.t : -1; }
    if (!d) { if (far < SEEN) begin(o); return; }
    if (hush && Math.hypot(x - d.fall.mid[0], z - d.fall.mid[2]) > APART) { begin(said); return; }
    const t = said === o ? ago : Math.min(0.25, (now - said.t) / 1000), flies = vy !== 0 && t > 0 && y > d.fall.body.floor(x, z) + 0.05, drop = flies ? G * t : 0;
    d.fall.least = far > NEAR ? 2 : 4; if (now - r.heard < HUSH) d.fall.lead(x + vx * t, y + (vy - drop / 2) * t, z + vz * t, vx, vy - drop, vz); d.fall.step(now); tell(d, now, emit);
  }
  /** Those who are down and in the way of others: nobody rides through them. Whoever flies high above the road is not. */
  const inWay: Lying[] = []; let balls: Float64Array | undefined;
  function lowest(): readonly Lying[] {
    inWay.length = 0; for (const { id, fall } of falls.all()) {
      if (fall.high + Math.min(0, fall.vel[1]) * 0.5 > 2.6) continue; const [x, y, z] = fall.mid, floor = y - fall.high; track.projectTo(x, z, live.s, spot); track.at(spot.s, road); const l = 1 / Math.hypot(road.tx, road.tz), tx = road.tx * l, tz = road.tz * l;
      balls = fall.body.balls(balls); let a = 0, b = 0, c = 0, d = 0; for (let k = 0; k < fall.body.plan.balls.length; k++) { const r = balls[k * 4 + 3], p = balls[k * 4] - x, q = balls[k * 4 + 2] - z, along = p * tx + q * tz, across = q * tx - p * tz; if (balls[k * 4 + 1] - floor > 2) continue; a = Math.min(a, along - r); b = Math.max(b, along + r); c = Math.min(c, across - r); d = Math.max(d, across + r); }
      inWay.push({ id, from: spot.s + a, to: spot.s + b, left: spot.d + c, right: spot.d + d, v: fall.vel[0] * tx + fall.vel[2] * tz, u: fall.vel[2] * tx - fall.vel[0] * tz });
    } return inWay;
  }
  /** A rival whose board has blown up flies off it, lies there for a while and is gone. */
  function blownOff(i: number, since: number, now: number): void {
    const { id, who, gear } = bots[i], o = near[i], d = falls.of(id);
    if (!d) { if (since < LATE) falls.begin(id, { who, gear, ...o }, now, blowOf('rocket', [o.vx, o.vy, o.vz], 0, 0, Math.round(arena.fates[i].goneAt))); return; }
    if (since > LIES || d.fall.still > 0.6) { const [x, y, z] = d.fall.mid; falls.end(id); emit({ type: 'blast', x, y: y + 0.3, z, size: 0.9, kind: 'zap' }); return; }
    d.fall.least = Math.hypot(o.x - live.x, o.z - live.z) > NEAR ? 2 : 4; d.fall.step(now); tell(d, now, emit);
  }

  const relOf = (id: string): Rel => { let r = others.get(id); if (!r) others.set(id, r = newRel()); return r; };

  function shelterOf(o: RiderNetState, r: Rel, fx: number, fz: number, ago: number): number {
    const dx = o.x + o.vx * ago - live.x, dz = o.z + o.vz * ago - live.z;
    let k = 0;
    if (dx * dx + dz * dz < 100 && !(o.flags & RiderFlags.Crashed) && live.speed > 5) {
      const along = dx * fx + dz * fz, side = Math.abs(dz * fx - dx * fz);
      k = smooth(0.7, 1.2, along) * (1 - smooth(4, 9, along)) * (1 - smooth(0.5, 1.15, side));
    }
    r.shelter = k > 0.3 ? Math.min(3, r.shelter + DT) : Math.max(0, r.shelter - DT * 0.5);
    return k;
  }

  /** Shoulder against shoulder: both give way. Who runs into somebody pays for it, who is hit from behind is only nudged aside.
   *  `share` is how much of the way apart falls on this rider. */
  function bump(o: RiderNetState, r: Rel, ago: number, now: number, share: number): void {
    let nx = live.x - o.x - o.vx * ago, nz = live.z - o.z - o.vz * ago; const d2 = nx * nx + nz * nz;
    if (d2 > BODIES * BODIES || d2 < 1e-6 || o.flags & UNTOUCHED || rider.q.safe > 0 || rider.q.ghost > 0 || Math.abs(live.y - o.y) > 1.5) return;
    const d = Math.sqrt(d2), b = rider.q; nx /= d; nz /= d;
    const fx = Math.sin(b.yaw), fz = Math.cos(b.yaw), front = nx * fx + nz * fz, right = nz * fx - nx * fz, out = right >= 0 ? 1 : -1;
    const mine = -(live.vx * nx + live.vz * nz), close = Math.max(0, mine + o.vx * nx + o.vz * nz), fresh = now - r.hit > 500; r.hit = now;
    if (close > (mine > 0 ? 7 : front > 0.7 ? Infinity : 9) && live.speed > 8 && finished === null && now > startMs + 5000) { b.tx = nx; b.tz = nz; rider.crash('rider'); return; }
    // slip past each other instead of pushing like carts: mostly sideways, to the side that is free already
    const push = Math.min(0.022, 0.006 + (BODIES - d) * 0.25) * (0.5 + share / 2);
    b.x -= fz * out * push; b.z += fx * out * push;
    if (front < 0) b.v = Math.max(Math.min(1, b.v), b.v + front * close * 0.3); else if (fresh) b.v += Math.min(1.2, front * close * 0.12);
    if (!fresh) return;
    b.yaw -= out * Math.min(0.05, 0.008 + close * 0.012); b.wob = Math.min(0.7, b.wob + 0.1 + 0.05 * close);
    emit({ type: 'bump', strength: clamp01(0.3 + close / 7) });
  }

  /** Whoever lies there is no road either: the wheels catch on an arm or a leg and go off to the side, which costs speed and balance but throws nobody down, and he gets a kick. */
  function stumble(now: number): void {
    const b = rider.q; if (b.safe > 0 || b.ghost > 0) return;
    for (const { id, fall } of falls.all()) {
      const { mid, vel } = fall; if (id === 'me' || Math.hypot(mid[0] - live.x, mid[2] - live.z) > 2.2) continue; balls = fall.body.balls(balls); let deep = 0, nx = 0, nz = 0;
      for (let k = 0; k < fall.body.plan.balls.length; k++) { const y = balls[k * 4 + 1] - live.y; if (y > 1.4 || y < -0.5) continue; const x = live.x - balls[k * 4], z = live.z - balls[k * 4 + 2], l = Math.max(1e-3, Math.hypot(x, z)), q = balls[k * 4 + 3] + 0.2 - l; if (q > deep) { deep = q; nx = x / l; nz = z / l; } }
      if (!deep) continue; const fx = Math.sin(b.yaw), fz = Math.cos(b.yaw), out = nz * fx - nx * fz >= 0 ? 1 : -1, push = Math.min(0.04, deep * 0.3), r = relOf(id), fresh = now - r.hit > 500; r.hit = now; b.x -= fz * out * push; b.z += fx * out * push;
      if (!fresh) continue; const hard = Math.max(0, (vel[0] - live.vx) * nx + (vel[2] - live.vz) * nz); fall.body.shove((live.vx - vel[0]) * 0.12, 0.5, (live.vz - vel[2]) * 0.12);
      b.v *= 1 - Math.min(0.2, 0.012 * hard); b.wob = Math.min(0.7, b.wob + 0.12 + 0.02 * hard); b.yaw -= out * 0.02; emit({ type: 'bump', strength: clamp01(0.3 + hard / 14) });
    }
  }

  function passing(o: RiderNetState, r: Rel, id: string, name: string, now: number): void {
    const gap = live.s - o.s, lead = gap > 2.2 ? 1 : gap < -2.2 ? -1 : r.lead;
    if (lead === r.lead) return;
    const first = r.lead === 0; r.lead = lead;
    if (first || now < startMs + 4000 || o.flags & (RiderFlags.Finished | RiderFlags.Gone)) return;
    if (lead < 0) { emit({ type: 'overtaken', id, name }); return; }
    const pays = now - r.paid > 9000, points = pays ? 100 : 0;
    if (pays) r.paid = now;
    style(points); emit({ type: 'overtake', id, name, points });
    if (r.shelter > 0.8 && pays) { style(60); emit({ type: 'draft', points: 60 }); }
    r.shelter = 0;
  }

  /** Cars set off inside the parking lot. When this rider already stands there, new ones stay out of the picture until the bend up the road hides them. */
  function unseen(i: number, now = q.clock): boolean {
    if (finished === null) return false;
    const s = traffic.where(i, now), then = traffic.where(i, finished);
    return s > track.finish - 300 && (then < 0 || s > then);
  }

  /** Moves him across, and what is shown of him for this step with him. */
  function shift(x: number, z: number): void {
    const b = rider.q; b.x += x; b.z += z; track.projectTo(b.x, b.z, b.s, spot); b.s = spot.s; b.d = spot.d; live.x = b.x; live.z = b.z; live.s = b.s; live.d = b.d;
  }
  /** Steel lets nobody through, not even somebody who cannot be hit just now or has finished: he goes aside in time, that ends his dash, and what is missing then the car pushes. */
  function squeeze(now: number): void {
    const b = rider.q; let go = 0; manners.ride(live, DT);
    if (!live.crash && (b.safe > 0 || b.ghost > 0 || finished !== null)) for (let i = 0; i < cars.length; i++) {
      const s = traffic.where(i, now); if (s < 0 || Math.abs(s - live.s) > 45 || unseen(i, now) || !traffic.pose(i, now, car)) continue;
      const w = manners.flee(car, live, gear), p = manners.shove(car, live, gear); if (Math.abs(w) > Math.abs(go)) go = w;
      if (p) shift(p.x, p.z); if (p || w * b.dashD < 0) b.dashT = -1;
    }
    aside += (go - aside) * 0.12; if (Math.abs(aside) < 0.02) return;
    track.at(live.s, road); const l = aside * DT / Math.hypot(road.tx, road.tz); shift(-road.tz * l, road.tx * l);
  }

  /** Hits, close passes and horns. */
  function roadUsers(now: number): void {
    const listen = n % 12 === 0;
    for (let i = 0; i < cars.length; i++) {
      const c = cars[i];
      if (c.due > 0 && now >= c.due) {                         // paid out once it is clear the rider is still standing
        c.due = -1;
        if (!live.crash) { const points = Math.round(lerp(170, 120, clamp01(c.gap / 1.4)) / 10) * 10; style(points); emit({ type: 'close_pass', gap: Math.max(0, c.gap), points, carId: i + 1 }); }
      }
      const s = traffic.where(i, now);
      if (s < 0 || unseen(i, now)) { c.ahead = 0; continue; }
      if (c.shock > 0 && now >= c.shock) { c.shock = -1; c.horn = now; emit({ type: 'horn', carId: i + 1 }); }                    // whoever has hit somebody blows his horn once more
      if (listen && Math.abs(s - live.s) < 140 && now - c.horn > 2600 && inTheWay(i, s, now)) { c.horn = now; emit({ type: 'horn', carId: i + 1 }); }
      if (Math.abs(s - live.s) > 16) { c.ahead = s > live.s ? 1 : -1; continue; }
      if (live.crash || !traffic.pose(i, now, car)) continue;
      const sy = Math.sin(car.yaw), cy = Math.cos(car.yaw), dx = live.x - car.x, dz = live.z - car.z;
      const front = dx * sy + dz * cy, side = dz * sy - dx * cy;                 // rider in the car's frame: ahead of it, to its right
      const ahead = front > 0 ? 1 : -1;
      if (c.ahead === 1 && ahead === -1) { c.gap = Math.abs(side) - CAR.halfWidth - 0.3; if (c.gap < 1.4 && rider.q.ghost <= 0) c.due = now + 350; }
      c.ahead = ahead;
      if (rider.q.safe > 0 || rider.q.ghost > 0 || finished !== null) continue;                                         // see squeeze
      const m = manners.meet(car, live, gear); if (!m) continue;
      const { nx, nz, lap } = m, b = rider.q, rvx = live.vx - sy * car.speed, rvz = live.vz - cy * car.speed, into = -(rvx * nx + rvz * nz), fast = Math.hypot(rvx, rvz);
      shift(nx * m.depth, nz * m.depth);
      if (into <= 0) continue;
      if (into / fast > T.glance || into > 6) { b.tx = nx; b.tz = nz; rider.crash('car'); continue; }
      rider.deflect(0, b.yaw + clamp(wrap(Math.atan2(Math.sin(b.yaw) * b.v + nx * into * 1.25, Math.cos(b.yaw) * b.v + nz * into * 1.25) - b.yaw), -0.2, 0.2));
      const light = lap < 0.1;                                   // only a shoulder brushed along it
      b.v = Math.max(2, b.v - (light ? 0.4 : 1.5) - into * (light ? 0.15 : 0.5)); b.wob = Math.min(0.85, b.wob + (light ? 0.2 : 0.45)); q.clean = false; c.gap = 9; c.due = -1;
      emit({ type: 'bump', strength: light ? 0.6 : 1 });
    }
  }

  function inTheWay(i: number, s: number, now: number): boolean {
    if (!traffic.pose(i, now, car)) return false;
    const blocks = (rs: number, d: number, v: number) => { const gap = s - rs; return gap > 3 && gap < 14 + (v + car.speed) * 1.1 && Math.abs(d - car.d) < 1.35; };
    if (blocks(live.s, live.d, live.speed)) return true;
    for (let k = 0; k < near.length; k++) {
      const o = near[k]; if (Math.abs(o.s - s) > 60 || o.flags & RiderFlags.Finished) continue;
      track.projectTo(o.x, o.z, o.s, spot); if (blocks(spot.s, spot.d, Math.hypot(o.vx, o.vz))) return true;
    }
    return false;
  }

  /** Solo only: the rivals' clock leans a little toward the nearest rival, never more than three percent. Aliens wait for whoever fell behind the first of them, up to
   *  a fifth: without them there is no fight. */
  function keepClose(): void {
    let gap = Infinity;
    for (let i = 0; i < near.length; i++) { const g = live.s - near[i].s; if (aliens ? g < gap && !(near[i].flags & RiderFlags.Gone) : Math.abs(g) < Math.abs(gap)) gap = g; }
    const goal = near.length && finished === null ? 1 + (aliens && gap < 0 ? 0.2 : 0.03) * clamp(gap / 45, -1, 1) : 1;
    q.rate += (goal - q.rate) * 0.05;
  }

  function show(f: number): void {
    const jump = Math.abs(live.x - prev.x) + Math.abs(live.z - prev.z) > 3 + live.speed * DT * 3;
    blend(out, jump ? live : prev, live, f);
    out.t = q.clock; out.score = q.score; out.crash = null;
    if (live.crash) { Object.assign(tumble, live.crash); tumble.time = Math.max(0, tumble.time - (1 - f) * DT); out.crash = tumble; }
    falls.show(f);
  }
  /** What is said about somebody who is down: he is where his body is. */
  function laid(o: RiderNetState, d: Down): RiderNetState {
    const [x, y, z] = d.fall.mid, high = d.fall.high; o.x = x; o.y = y - high + Math.max(0, high - MIDDLE); o.z = z; [o.vx, o.vy, o.vz] = d.fall.vel; o.lean = o.crouch = o.board = o.slide = 0; o.flags = o.flags & ~(RiderFlags.Gone | RiderFlags.Struck) | RiderFlags.Crashed; return o;
  }

  /** Others as they are drawn, for shots on their way. */
  let drawn: readonly OtherRider[] = [];
  function where(id: string): RiderNetState | null {
    if (id === 'me') return out;
    for (const b of bots) if (b.id === id) return b.state;
    for (const p of drawn) if (p.id === id) return p.state;
    return null;
  }

  const session: SessionPlus = {
    arena: arena.view, receive: arena.receive, takeActions: arena.takeActions, takeKnocks: arena.takeKnocks, setKnocks: arena.setKnocks,
    get rider() { return out; }, bots, cars: traffic.cars, slide, traffic: seen, fallen: falls.of,
    beside: (o, gear) => { const d = falls.of(o.id); return d ? laid({ ...o.state }, d) : manners.beside(o.id, o.state, gear, q.clock, opt.whoOf?.(o.id)); },
    put(s, d, v, turn = 0) { falls.end('me'); rider.place(s, d, v); rider.q.safe = 0; rider.q.yaw += turn; live.yaw = rider.q.yaw; copy(prev, live); },
    trip(cause) { rider.crash(cause); },
    get clock() { return q.clock; }, get finished() { return finished; }, get topSpeed() { return q.top; },
    update(clock, controls, people) {
      events.length = 0;
      if (!(clock > q.clock - 250) || Number.isNaN(n)) sync(clock);
      q.clock = clock; drawn = people;
      for (const k of PRESSES) { const on = controls[k] === true; if (on && !down[k]) press[k] = true; down[k] = on; }             // kept until the next step takes it
      const goal = Math.ceil(clock / STEP_MS - 1e-6);
      // after a long pause (hidden tab) the rider goes on from where he was instead of riding blind
      if (goal - n > 120) { if (opt.solo) for (let i = 0; i < lean.length; i++) lean[i] += (goal - 1 - n) * STEP_MS * (q.rate - 1); n = goal - 1; arena.woke(goal * STEP_MS); if (live.crash) rider.respawn(); rider.q.safe = Math.max(rider.q.safe, 1); }              // a car may be where he is by now
      while (n < goal) { if (n === goal - 1) copy(prev, live); advance(controls, people, clock); n++; }
      const f = clamp01(1 - (n * STEP_MS - clock) / STEP_MS);
      show(f); traffic.sample(clock, unseen);
      for (let i = 0; i < bots.length; i++) { rivals.at(i, lerp(ownWas[i], own[i], f), bots[i].state); arena.mark(i, clock, bots[i].state); }
      manners.give(views, clock); for (let i = 0; i < views.length; i++) manners.rounded(i, views[i], f); for (const b of bots) { const d = falls.of(b.id); if (d) laid(b.state, d); }
      for (const d of falls.all()) if (d.id !== 'me' && !/^bot\d+$/.test(d.id) && !people.some(p => p.id === d.id)) falls.end(d.id);
      arena.show(clock, out.s, where);
      return events;
    },
    respawn(restart = false) {
      if (restart) { toGrid(); show(1); } else if (live.crash) rider.ask(); else if (finished === null && q.started) { q.clean = false; rider.respawn(); }
    },
    place(people) {
      // finished riders first by time, then by distance
      const mine = finished ?? Infinity;
      let place = 1, of = 1;
      const count = (done: number | null, s: number) => { of++; if ((done ?? Infinity) < mine || (done === null && finished === null && s > out.s)) place++; };
      for (let i = 0; i < bots.length; i++) count(bots[i].finishMs, bots[i].state.flags & RiderFlags.Gone ? -1 : bots[i].state.s);
      for (let i = 0; i < people.length; i++) if (!people[i].bot) { const r = others.get(people[i].id); count(r && r.done >= 0 ? r.done : null, people[i].state.s); }
      return { place, of };
    },
    expectedFinish: i => bots[i].finishMs ?? arena.fates[i].when(rivals.finishMs(i) - lean[i]),
    rivalClockAt: (i, s) => rivals.clockAt(i, s), charge: arena.charge, finishes: arena.finishes,
    solids(h) { const b = rider.q, at = rider.posture(); for (const o of h.near(b.x, b.z)) if ((!o.light || o.soft) && at.meet(o, b.y)) return false; solid = h; return true; },
  };
  return session;
}

function copy(o: RiderState, a: RiderState): void {
  o.x = a.x; o.y = a.y; o.z = a.z; o.vx = a.vx; o.vy = a.vy; o.vz = a.vz; o.yaw = a.yaw; o.board = a.board; o.lean = a.lean; o.crouch = a.crouch; o.slide = a.slide;
  o.steer = a.steer; o.s = a.s; o.speed = a.speed; o.d = a.d; o.nx = a.nx; o.ny = a.ny; o.nz = a.nz; o.handX = a.handX; o.handY = a.handY; o.handZ = a.handZ;
  o.brake = a.brake; o.bump = a.bump; o.draft = a.draft; o.wobble = a.wobble; o.push = a.push; o.flags = a.flags; o.hand = a.hand; o.grounded = a.grounded; o.surface = a.surface;
}
/** Between two steps. Angles are continuous inside the simulation and wrapped only here. */
function blend(o: RiderState, a: RiderState, b: RiderState, f: number): void {
  o.x = lerp(a.x, b.x, f); o.y = lerp(a.y, b.y, f); o.z = lerp(a.z, b.z, f); o.vx = lerp(a.vx, b.vx, f); o.vy = lerp(a.vy, b.vy, f); o.vz = lerp(a.vz, b.vz, f);
  o.yaw = wrap(lerp(a.yaw, b.yaw, f)); o.board = lerp(a.board, b.board, f); o.lean = lerp(a.lean, b.lean, f); o.crouch = lerp(a.crouch, b.crouch, f);
  o.slide = lerp(a.slide, b.slide, f); o.steer = lerp(a.steer, b.steer, f); o.s = lerp(a.s, b.s, f); o.speed = lerp(a.speed, b.speed, f); o.d = lerp(a.d, b.d, f);
  o.nx = lerp(a.nx, b.nx, f); o.ny = lerp(a.ny, b.ny, f); o.nz = lerp(a.nz, b.nz, f);
  o.handX = b.hand && !a.hand ? b.handX : lerp(a.handX, b.handX, f); o.handY = b.hand && !a.hand ? b.handY : lerp(a.handY, b.handY, f); o.handZ = b.hand && !a.hand ? b.handZ : lerp(a.handZ, b.handZ, f);
  o.brake = lerp(a.brake, b.brake, f); o.bump = lerp(a.bump, b.bump, f); o.draft = lerp(a.draft, b.draft, f); o.wobble = lerp(a.wobble, b.wobble, f);
  o.push = b.push < 0 ? -1 : a.push < 0 || a.push > b.push ? b.push : lerp(a.push, b.push, f);
  o.flags = b.flags; o.hand = b.hand; o.grounded = b.grounded; o.surface = b.surface;
}
