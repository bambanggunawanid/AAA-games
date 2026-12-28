/** Rivals. Their run is worked out ahead of the race clock, all of them together, from nothing but road and seed,
 *  stored at 20 Hz and played back by that clock: the same on every client, whatever its frame rate and however far
 *  ahead it is. The whole race at once would take a phone half a second, just when somebody has pressed "Ride". */
import { RiderFlags, type RiderNetState } from '../net/types.ts';
import type { BotView } from './types.ts';
import { clamp, clamp01, lerp, noise, random, smooth, wrap } from './math.ts';
import { ridingLine } from './line.ts';
import { gridSpot, parkSpot } from './spots.ts';
import { newSample, type Road } from './track.ts';
import { G, T } from './tuning.ts';

/** Aliens, on hoverboards. */
const THEIRS = ['Quill', 'Xolo', 'Vorn', 'Krax', 'Zorba', 'Moxi', 'Quonk', 'Vortle', 'Kraab', 'Zorn', 'Moxo'], LIVES = 3;
const NAMES = ['Mara', 'Teo', 'Juno', 'Kai', 'Ines', 'Rafa', 'Wren', 'Otis', 'Lena', 'Dario', 'Bea', 'Milo', 'Sol', 'Zoe'];
const DT = 1 / 40, KEEP = 2, RATE = 40 / KEEP;                    // simulated at 40 Hz, stored at 20
const RAD = Math.PI / 180;
export const MAX_BOTS = 11;

export { gridSpot };

const enum C { x, y, z, vx, vy, vz, yaw, board, lean, crouch, slide, steer, s, flags, size }

interface Pilot {
  skill: number; corner: number; brake: number; low: number; wait: number; bias: number; seed: number; react: number;
  errors: { s: number; kind: 'wide' | 'wobble'; done: boolean }[];
  s: number; v: number; d: number; dv: number; crouch: number; arms: number; stride: number; pushes: number;
  phase: 0 | 1 | 2 | 3; slideT: number; goal: number; ang: number; angV: number; dir: number; aside: number; calm: number; wobble: number; wide: number;
  lean: number; steer: number; draft: number; stop: { s: number; d: number }; finish: number; acc: number;
}

export interface Bots {
  readonly views: readonly BotView[];
  /** Puts every rival where it is at rival clock `ms`; `raceMs` is what finish times are shown in. */
  sample(ms: number): void;
  /** One rival at one moment. */
  at(i: number, ms: number, out: RiderNetState): RiderNetState;
  /** Rival clock at which rival i crosses the line, or Infinity when it has not by `ms`: so far the run has to be known. */
  finishBy(i: number, ms: number): number;
  /** The same for good, which takes the whole run. */
  finishMs(i: number): number;
  /** Works a little ahead, so that nobody has to wait for much at once. */
  more(steps?: number): void;
  /** Rival clock at which rival i passes s, for the title film. */
  clockAt(i: number, s: number): number;
}

export const newNetState = (): RiderNetState => ({ t: 0, x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0, yaw: 0, board: 0, lean: 0, crouch: 0, slide: 0, steer: 0, s: 0, flags: 0, score: 0 });

export function createBots(track: Road, seed: number, count: number, aliens = false): Bots {
  const n = clamp(Math.round(count), 0, MAX_BOTS), rnd = random(seed ^ 0x2b0775);
  const names = (aliens ? THEIRS : NAMES).slice();
  for (let i = names.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [names[i], names[j]] = [names[j], names[i]]; }
  const views: BotView[] = [];
  const pilots: Pilot[] = [];
  for (let i = 0; i < n; i++) {
    // Nico is the one to beat on the first day; the others are spread up to the last one, who hardly wastes a metre
    const skill = aliens ? lerp(0, 0.45, n > 1 ? i / (n - 1) : 0.5) : i === 0 ? 0.2 : n === 2 ? 0.85 : lerp(0.48, 1, (i - 1) / (n - 2)) + (i < n - 1 ? (rnd() - 0.5) * 0.06 : 0);
    views.push({ id: `bot${i}`, name: aliens ? names[i] : i === 0 ? 'Nico' : names[i - 1], bot: true, skill, look: i, who: aliens ? 6 + i % 2 : 0, gear: aliens ? 3 : 0, hp: aliens ? LIVES : 0, maxHp: aliens ? LIVES : 0, finishMs: null, state: newNetState() });
    pilots.push(pilot(track, seed + 977 * i, skill, n - 1 - i));             // the quickest stand in front, so nobody has to climb over the others
  }
  const all = race(track, pilots, aliens), { runs } = all;

  function at(i: number, ms: number, o: RiderNetState): RiderNetState {
    all.to(ms); const { data: a, n: len } = runs[i], p = clamp(ms / 1000 * RATE, 0, len - 1), k = Math.min(p | 0, len - 2), f = p - k, h = 1 / RATE;
    const q = k * C.size, r = q + C.size, g = 1 - f;
    const h00 = (1 + 2 * f) * g * g, h10 = f * g * g * h, h01 = f * f * (3 - 2 * f), h11 = -f * f * g * h;       // Hermite, slopes are the stored velocities
    const e0 = 6 * f * f - 6 * f, d10 = 3 * f * f - 4 * f + 1, d11 = 3 * f * f - 2 * f;
    o.x = a[q] * h00 + a[q + C.vx] * h10 + a[r] * h01 + a[r + C.vx] * h11;
    o.y = a[q + C.y] * h00 + a[q + C.vy] * h10 + a[r + C.y] * h01 + a[r + C.vy] * h11;
    o.z = a[q + C.z] * h00 + a[q + C.vz] * h10 + a[r + C.z] * h01 + a[r + C.vz] * h11;
    o.vx = (a[q] - a[r]) * e0 * RATE + a[q + C.vx] * d10 + a[r + C.vx] * d11;
    o.vy = (a[q + C.y] - a[r + C.y]) * e0 * RATE + a[q + C.vy] * d10 + a[r + C.vy] * d11;
    o.vz = (a[q + C.z] - a[r + C.z]) * e0 * RATE + a[q + C.vz] * d10 + a[r + C.vz] * d11;
    o.yaw = wrap(a[q + C.yaw] + (a[r + C.yaw] - a[q + C.yaw]) * f);
    o.board = lerp(a[q + C.board], a[r + C.board], f); o.lean = lerp(a[q + C.lean], a[r + C.lean], f); o.crouch = lerp(a[q + C.crouch], a[r + C.crouch], f);
    o.slide = lerp(a[q + C.slide], a[r + C.slide], f); o.steer = lerp(a[q + C.steer], a[r + C.steer], f); o.s = lerp(a[q + C.s], a[r + C.s], f);
    o.flags = a[(f < 0.5 ? q : r) + C.flags]; o.t = ms; o.score = 0;
    return o;
  }

  return {
    views, at,
    sample(ms) { for (let i = 0; i < n; i++) at(i, ms, views[i].state); },
    finishBy(i, ms) { all.to(ms); return pilots[i].finish || (all.over ? 0 : Infinity); },
    finishMs(i) { all.to(Infinity); return pilots[i].finish; },
    more(steps = 1) { for (; steps > 0 && !all.over; steps--) all.step(); },
    clockAt(i, s) {
      while (!all.over && runs[i].at < s) all.step(); const { data, n: len } = runs[i]; let lo = 0, hi = len - 1;
      while (hi - lo > 1) { const m = (lo + hi) >> 1; if (data[m * C.size + C.s] < s) lo = m; else hi = m; }
      const a = data[lo * C.size + C.s], b = data[hi * C.size + C.s];
      return (lo + (b > a ? clamp01((s - a) / (b - a)) : 0)) / RATE * 1000;
    },
  };
}

function pilot(track: Road, seed: number, skill: number, slot: number): Pilot {
  const rnd = random(seed), at = gridSpot(track, slot), errors: Pilot['errors'] = [];
  const span = track.finish - track.start, many = rnd() < 0.5 + 0.4 * (1 - skill) ? 2 : 1;
  for (let i = 0; i < many; i++) errors.push({ s: track.start + span * (0.14 + 0.38 * i + 0.34 * rnd()), kind: rnd() < 0.6 ? 'wide' : 'wobble', done: false });
  return {
    skill, corner: lerp(0.84, 0.985, skill), brake: lerp(3.4, 5.4, skill), low: lerp(0.62, 1, skill), wait: lerp(0.95, 0.12, skill),
    bias: (rnd() - 0.5) * 0.7, seed, react: lerp(0.42, 0.12, skill) + rnd() * 0.12, errors,
    s: at.s, d: at.d, v: 0, dv: 0, crouch: 0, arms: 0, stride: -1, pushes: 4, phase: 0, slideT: 0, goal: 0, ang: 0, angV: 0, dir: 1, aside: 0, calm: 0,
    wobble: 0, wide: 0, lean: 0, steer: 0, draft: 0, stop: { s: 0, d: 0 }, finish: 0, acc: 0,
  };
}

/** Everybody's run, step by step. Each rider is a point on the road (s, d) with the same forces as the player. */
function race(track: Road, pilots: Pilot[], aliens: boolean) {
  const line = ridingLine(track), len = line.d.length, n = pilots.length;
  const kappa = new Float64Array(len), grade = new Float64Array(len), wide = new Float64Array(len);
  for (let s = 0; s < len; s++) { kappa[s] = track.kappaAt(s); wide[s] = track.halfWidth(s, 1); }
  { const o = newSample(); for (let s = 0; s < len; s++) grade[s] = track.at(s, o).grade; }
  const read = (a: Float64Array, s: number) => { const p = clamp(s, 0, len - 1.001), i = p | 0; return a[i] + (a[i + 1] - a[i]) * (p - i); };

  // how fast each may be at every metre: own corner speed, then what can still be slid off before it, then what plain standing up takes care of
  const limit: Float64Array[] = [], slideFrom: Float64Array[] = [], riseFrom: Float64Array[] = [];
  for (const p of pilots) {
    const c = new Float64Array(len), b = new Float64Array(len), r = new Float64Array(len);
    for (let s = len - 1; s >= 0; s--) {
      c[s] = line.v[s] * p.corner;
      b[s] = s === len - 1 ? c[s] : Math.min(c[s], Math.sqrt(b[s + 1] ** 2 + 2 * p.brake));
      const air = (T.halfRho * T.cdaStand / T.mass * r[s + 1] ** 2 + T.slope * G * grade[s]) / T.inertia;         // gained drag minus the hill
      r[s] = s === len - 1 ? c[s] : Math.min(b[s], Math.sqrt(r[s + 1] ** 2 + 2 * Math.max(0.15, air)));
    }
    limit.push(c); slideFrom.push(b); riseFrom.push(r);
  }

  const runs = pilots.map(() => newRun(track, aliens)), order = pilots.map((_, i) => i);
  const steps = 420 / DT; let step = 0, parked = 0, down = 0, over = !n;
  const save = (i: number) => {
    const p = pilots[i], over = p.phase === 2;
    runs[i].add(p.s, p.d, -p.ang + 0.1 * p.wobble * Math.sin(p.s * 1.7), p.phase === 2 || p.phase === 1 ? lerp(p.lean, p.dir * 0.95, smooth(0.05, 0.35, p.slideT)) : p.lean, p.crouch,
      smooth(4 * RAD, 42 * RAD, Math.abs(p.ang)), p.steer,
      (p.stride >= 0 ? RiderFlags.Pushing : 0) | (over && p.slideT > 0.18 ? RiderFlags.HandDown : 0) | (p.arms > 0.4 ? RiderFlags.Braking : 0)
      | (p.finish > 0 ? RiderFlags.Finished : 0) | (p.draft > 0.25 ? RiderFlags.Drafting : 0));
  };
  for (let i = 0; i < n; i++) save(i);

  function next(): void {
    const time = ++step * DT; parked = 0;
    order.sort((a, b) => pilots[b].s - pilots[a].s);
    for (const i of order) {
      const p = pilots[i];
      if (p.finish > 0 && p.v === 0) { parked++; continue; }
      if (time > p.react) drive(p, i, time);
    }
    // whatever else happens, two boards never share one spot
    for (let a = 0; a < n; a++) for (let b = a + 1; b < n; b++) {
      const p = pilots[order[a]], q = pilots[order[b]], ds = p.s - q.s, dd = p.d - q.d;
      if ((p.finish > 0 && p.v === 0) || (q.finish > 0 && q.v === 0)) continue;
      if (Math.abs(ds) < 1.9 && Math.abs(dd) < 0.95) {
        const by = Math.sign(dd || 1) * 0.9 * DT; p.d = clamp(p.d + by, -1.6, 3); q.d = clamp(q.d - by, -1.6, 3);
        if (ds > 0.2) q.v = Math.max(0.5, Math.min(q.v, p.v - 0.4));
      }
    }
    if (step % KEEP === 0) for (let i = 0; i < n; i++) save(i);
    if (step >= steps || parked >= n) { over = true; for (const r of runs) r.end(); }
  }

  function drive(p: Pilot, i: number, time: number): void {
    const s = p.s, v = p.v, done = p.finish > 0, k = read(kappa, s), kl = read(line.k, s);
    // mistakes: a bend taken too wide, or a shaky moment on the straight
    for (const m of p.errors) if (!m.done && s > m.s) {
      if (m.kind === 'wide' ? Math.abs(kl) > 0.012 : Math.abs(kl) < 0.004 && v > 15) { m.done = true; if (m.kind === 'wide') p.wide = 1; else p.wobble = 1; }
    }
    p.wide = Math.max(0, p.wide - DT / 2.6); p.wobble = Math.max(0, p.wobble - DT / 1.6);

    // the others: shelter behind them, room beside them
    let shelter = 0, room = 0, leader = 99, dodge = 0;
    for (let j = 0; j < n; j++) if (j !== i) {
      const o = pilots[j], ds = o.s - s, dd = o.d - p.d;
      if (done) {                                              // down the parking lot one after the other, everyone in his own column
        if (ds > 0 && ds < 3.4 && Math.abs(dd) < 0.95) leader = Math.min(leader, o.v + (ds - 2) * 0.9);
        continue;
      }
      if (ds > 0.8 && ds < 9) shelter = Math.max(shelter, (1 - smooth(4, 9, ds)) * (1 - smooth(0.5, 1.1, Math.abs(dd))));
      const reach = 3.2 + Math.max(0, v - o.v) * 1.3;
      if (ds > -1.6 && ds < reach && Math.abs(dd) < 1.25) {
        const side = dd > 0 ? -1 : 1, hi = read(wide, s) - 0.7, fits = side > 0 ? o.d + 1.25 < hi : o.d - 1.25 > -0.35;
        dodge = o.d + (fits ? side : -side) * 1.3; room = 1;
        if (ds > 0.3 && Math.abs(dd) < 0.95 && ds < 2.4 + Math.max(0, v - o.v) * 0.7) leader = Math.min(leader, o.v + (ds - 2.2) * 0.8);
      }
    }
    p.draft += (shelter - p.draft) * 0.12; p.aside += (room - p.aside) * (room > p.aside ? 0.16 : 0.035);
    const goal = done ? p.stop.d : read(line.d, s + v * 0.12) + p.bias * smooth(0, 60, s - track.start) + 0.25 * noise(s / 55, p.seed) - Math.sign(kl) * p.wide * 1.1;
    const lane = clamp(lerp(goal, room ? dodge : p.d, p.aside), -0.3, read(wide, s) - 0.8);
    const w = done ? 1.4 : 1.5 + v * 0.03, dA = clamp(w * w * (lane - p.d) - 2 * w * p.dv, -3.2, 3.2);
    p.dv += dA * DT; if (v < 5) p.dv = clamp(p.dv, -v * 0.35, v * 0.35);

    // slide when the brake curve says so, long enough to look like one, off once the speed for the bend is reached
    const brakeAt = read(slideFrom[i], s + v * 0.04);
    if (p.phase === 0 && !done && v > brakeAt + 0.1 && v > 7) {
      p.phase = 1; p.slideT = 0; p.goal = 99;
      for (let q = s; q < s + 75; q += 3) p.goal = Math.min(p.goal, read(limit[i], q));
      p.goal -= p.wide > 0.5 ? 1.8 : 0.1;
      let bend = 0; for (let q = 0; q < 5; q++) bend += read(kappa, s + 8 + q * 9);
      p.dir = Math.sign(bend) || 1;
    }
    p.slideT += DT;
    if (p.phase === 1 && p.slideT > 0.16) p.phase = v - p.goal > 1.1 ? 2 : 3;
    if (p.phase === 2 && (v < p.goal || (v < brakeAt - 1.2 && p.slideT > 0.5) || v < 4)) p.phase = 3;
    if (done) { const need = v * v / (2 * Math.max(0.4, p.stop.s - s)); if (p.phase === 0 && need > 4.2 && v > 7) { p.phase = 1; p.slideT = 0; p.dir = p.d < 1.5 ? -1 : 1; p.goal = 6; } }
    const turnIn = clamp01(Math.abs(kl) * v * v / (0.8 * G)), ang = p.phase === 1 ? 35 : p.phase === 2 ? lerp(74, 57, turnIn) : 0;
    const wa = p.phase === 1 ? 32 : p.phase === 2 ? 11 : 15;
    p.angV += (wa * wa * (ang * RAD * p.dir - p.ang) - 2 * wa * p.angV) * DT; p.ang += p.angV * DT;
    if (p.phase === 3 && Math.abs(p.ang) < 4 * RAD) p.phase = 0;

    // tuck, stand or spread the arms: the careful stand up long before the bend, the quick one tucks until the board goes sideways
    const need = v * v * Math.abs(kl) / G, room2 = lerp(read(riseFrom[i], s + v * 0.25), read(slideFrom[i], s + v * 0.12), smooth(0.35, 0.95, p.skill)) - v;
    p.calm = need < lerp(0.5, 0.74, p.skill) && room2 > 0 && p.phase === 0 && p.wobble === 0 ? p.calm + DT : 0;
    const tuck = !done && v > 6 && p.stride < 0 && p.calm > p.wait;
    const low = p.phase === 2 ? 0.6 : p.phase === 1 ? 0.35 : tuck ? p.low : 0;
    p.crouch += (low - p.crouch) * (low > p.crouch ? 0.15 : 0.22);
    p.arms += ((done && v > 3 ? 1 : p.phase === 0 && room2 < -0.6 && v > 9 ? 1 : 0) - p.arms) * 0.18;

    // forces along the road, the same as the player's
    const cda = lerp(lerp(T.cdaStand, T.cdaTuck, p.crouch), T.cdaWide, p.arms) * (1 - T.draftCut * p.draft), g = -read(grade, s);
    let acc = (T.slope * G * g - T.roll * G - T.halfRho * cda / T.mass * v * v) / T.inertia;
    const deg = Math.abs(p.ang) / RAD;
    if (deg > 2) acc -= G * (deg < 55 ? T.brakeLow * Math.pow(deg / 55, 0.6) : T.brakeLow + (T.brakeHigh - T.brakeLow) * (deg - 55) / 25);
    const fast = v - read(limit[i], s); if (fast > 0 && p.phase === 0 && !done) acc -= Math.min(T.scrub, fast * 5);
    acc -= p.wobble > 0 ? 1.1 : 0;
    if (leader < v) acc = Math.min(acc, Math.max(done ? -6 : -99, (leader - v) * 4));
    if (done && v < 11) acc = Math.min(acc, -v * v / (2 * Math.max(0.3, p.stop.s - s)));
    if (p.stride < 0 && p.pushes > 0 && v < 7.5 && !done) { p.stride = 0; p.pushes--; }
    if (p.stride >= 0) { p.stride += DT / T.pushTime; if (p.stride > 0.22 && p.stride <= 0.58) acc += T.pushGain / (T.pushTime * 0.36); if (p.stride >= 1) p.stride = -1; }
    p.acc = acc;
    const v1 = Math.max(0, v + acc * DT), along = Math.sqrt(Math.max(0.2, 1 - (p.dv / Math.max(v, 1)) ** 2));
    const ds = (v + v1) / 2 * along * DT / (1 - k * p.d);
    if (!done && s + ds >= track.finish) { p.finish = (time - DT + DT * (track.finish - s) / ds) * 1000; p.stop = parkSpot(track, down++, true); }
    p.s += ds; p.d += p.dv * DT; p.v = done && (v1 < 0.2 || p.s > p.stop.s) ? 0 : v1;

    // body: leaning with the path it rides
    const path = k / (1 - k * p.d) + dA / Math.max(9, v * v), lean = clamp(path * v * v / (T.overAsk * T.gripRoad * G), -1, 1);
    p.lean += (lean - p.lean) * 0.2; p.steer += (clamp(lean * 1.1 + (lean - p.lean) * 1.5, -1, 1) - p.steer) * 0.3;
  }

  return {
    runs, step: next, get over() { return over; },
    /** Goes on until everything is known that a rival does at `ms`. */
    to(ms: number) { const last = ms < 1e7 ? Math.max(0, ms / 1000 * RATE | 0) + 2 : Infinity; while (!over && runs[0].n < last) next(); },
  };
}

/** One rival's run as it is kept: road coordinates turned to world space, with velocities that match the positions so that playback is smooth. A sample is only complete when the one after it is known. */
function newRun(track: Road, alien: boolean) {
  const road = newSample(), size = C.size; let a = new Float32Array(1200 * size), made = 0, n = 0, yaw = 0;
  /** Velocity and heading of sample i; `last` is the last one that has a place. */
  function close(i: number, last: number): void {
    const o = i * size, p = Math.max(0, i - 1) * size, q = Math.min(last, i + 1) * size, k = RATE / ((q - p) / size);
    const vx = (a[q] - a[p]) * k, vy = (a[q + C.y] - a[p + C.y]) * k, vz = (a[q + C.z] - a[p + C.z]) * k;
    if (vx * vx + vz * vz > 0.04) yaw += wrap(Math.atan2(vx, vz) - yaw);                                     // keeps looking the same way when standing
    a[o + C.vx] = vx; a[o + C.vy] = vy; a[o + C.vz] = vz; a[o + C.yaw] = yaw; n = i + 1;
  }
  return {
    get data() { return a; }, /** Samples that are complete. */ get n() { return n; }, /** How far down the road they reach. */ get at() { return n > 1 ? a[(n - 1) * size + C.s] : -Infinity; },
    add(s: number, d: number, board: number, lean: number, crouch: number, slide: number, steer: number, flags: number): void {
      if ((made + 2) * size > a.length) { const more = new Float32Array(a.length * 2); more.set(a); a = more; }
      track.at(s, road); const o = made * size, l = 1 / Math.hypot(road.tx, road.tz);
      a[o] = road.x - road.tz * l * d; a[o + C.y] = track.surfaceY(s, d); a[o + C.z] = road.z + road.tx * l * d; a[o + C.s] = s;
      a[o + C.board] = board; a[o + C.lean] = lean; a[o + C.crouch] = crouch; a[o + C.slide] = slide; a[o + C.steer] = steer; a[o + C.flags] = flags;
      // on a hoverboard: no foot and no glove on the road, and a wide drift where a longboard stands across
      if (alien) { a[o + C.flags] &= ~(RiderFlags.Pushing | RiderFlags.HandDown); a[o + C.board] *= 0.62; }
      if (!made) yaw = Math.atan2(road.tx, road.tz); if (made++) close(made - 2, made - 1);
    },
    /** The last sample is held. */
    end(): void { a.copyWithin(made * size, (made - 1) * size, made * size); made++; close(made - 2, made - 1); close(made - 1, made - 1); },
  };
}
