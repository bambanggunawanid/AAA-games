/** Scripted people. They see the session as a player does (with a delay), decide, and press keys. */
import type { Controls, GameEvent, Ground, Obstacle, SessionOptions } from '../../src/game/types.ts';
import { rampSteer } from '../../src/game/keys.ts';
import { ridingLine } from '../../src/game/line.ts';
import { clamp, lerp, random, wrap } from '../../src/game/math.ts';
import { createSession, type SessionPlus } from '../../src/game/session.ts';
import type { Road } from '../../src/game/track.ts';

export interface Skill {
  delay: number;                 // s between seeing and doing
  look: number;                  // s of road looked ahead for steering
  dead: number;                  // how far off the lean may be before a key is pressed
  analog: boolean;               // stick instead of keys
  corner: number;                // share of the possible speed dared in bends
  brake: number;                 // m/s2 counted on when judging where to slide, 0 = never slides
  tuck: number;                  // s of clear road wanted before tucking, Infinity = never tucks
  drag: boolean;                 // holds the slide all the way round the bend
  kick: boolean;                 // taps space when running wide
  line: number;                  // 0 rides the lane centre, 1 the quick line
  slop: number;                  // random error of judgement
}
export const NOVICE: Skill = { delay: 0.28, look: 0.8, dead: 0.3, analog: false, corner: 1, brake: 0, tuck: Infinity, drag: false, kick: false, line: 0, slop: 0.25 };
export const DECENT: Skill = { delay: 0.2, look: 0.75, dead: 0.17, analog: false, corner: 0.88, brake: 4.2, tuck: 1.5, drag: false, kick: false, line: 0.6, slop: 0.08 };
export const DRAGGER: Skill = { ...DECENT, drag: true };
export const EXPERT: Skill = { delay: 0.08, look: 0.62, dead: 0.06, analog: true, corner: 1.055, brake: 5, tuck: 0.3, drag: false, kick: true, line: 1, slop: 0 };

export function createDriver(track: Road, k: Skill, seed = 1) {
  const line = ridingLine(track), n = line.d.length, rnd = random(seed);
  const at = (a: Float64Array, s: number) => { const p = clamp(s, 0, n - 1.001), i = p | 0; return a[i] + (a[i + 1] - a[i]) * (p - i); };
  // speed he believes he may have at every metre
  const need = new Float64Array(n); let mood = 1;
  for (let s = n - 1; s >= 0; s--) {
    if (s % 90 === 0) mood = 1 + (rnd() - 0.5) * 2 * k.slop;
    const own = line.v[s] * k.corner * (k.line < 1 ? lerp(0.95, 1, k.line) : 1) * mood;
    need[s] = s === n - 1 ? own : Math.min(own, Math.sqrt(need[s + 1] ** 2 + 2 * (k.brake || 1)));
  }
  const seen: { t: number; s: number; d: number; e: number; v: number; lean: number }[] = [];
  const out: Controls = { steer: 0, tuck: false, brake: false, slide: false };
  let key = 0, held = 0, steer = 0, sliding = false, slideT = 0, kickT = -9, last = 0;
  return (session: SessionPlus, clock: number): Controls => {
    const r = session.rider, t = clock / 1000, dt = clamp(t - last, 0, 0.1); last = t;
    const road = track.at(r.s);
    seen.push({ t, s: r.s, d: r.d, e: wrap(Math.atan2(road.tx, road.tz) - r.yaw), v: r.speed, lean: r.lean });
    while (seen.length > 1 && seen[1].t <= t - k.delay) seen.shift();
    const p = seen[0], v = Math.max(3, p.v), late = t - p.t, s = p.s + v * late;               // he allows for his own delay, roughly
    if (r.crash) { session.respawn(); sliding = false; key = 0; steer = 0; out.steer = 0; out.tuck = out.brake = out.slide = false; return out; }

    // steering: aim at a point on the chosen line, turn that into a lean
    const L = 5 + v * k.look, goalD = (q: number) => lerp(1.7, at(line.d, q), k.line);
    let bend = 0; for (let i = 0; i < 6; i++) bend += track.kappaAt(s + L * (i + 0.5) / 6) * (1 - (i + 0.5) / 6);
    bend *= L * L / 6;                                                                         // how far the road moves sideways within L
    const d = p.d + Math.sin(p.e) * v * late, off = bend + goalD(s + L) - d - Math.sin(p.e) * L;
    const curve = 2 * off / (L * L), want = clamp(curve * v * v / 10.4, -1, 1);
    if (k.analog) { steer += clamp(want * 1.1 - steer, -dt / 0.07, dt / 0.07); }
    else {
      held += dt;
      const miss = want - r.lean * 0.6 - p.lean * 0.4, dead = k.dead * clamp((v * v) / 64, 0.15, 1);       // slow bends take little lean, he still sees himself drift
      const next = Math.abs(want) > 0.9 ? Math.sign(want) : miss > dead ? 1 : miss < -dead ? -1 : 0;
      if (next !== key && held > 0.09) { key = next; held = 0; }
      steer = rampSteer(steer, key, dt);
    }
    out.steer = steer;

    // speed
    const allowed = at(need, s), speed = r.speed;
    slideT += dt;
    if (k.brake > 0) {
      if (!sliding && speed > allowed + 0.4 && speed > 7) { sliding = true; slideT = 0; }
      else if (sliding && slideT > 0.3) {
        let low = 99; for (let q = 0; q < 45; q += 3) low = Math.min(low, at(line.v, s + q) * k.corner);
        const bendy = Math.abs(track.kappaAt(s)) > 0.008 || Math.abs(track.kappaAt(s + 14)) > 0.008;
        if (k.drag ? !bendy || speed < 6 : speed < Math.max(low, allowed - 2.5) + 0.2) sliding = false;
      }
    }
    out.slide = sliding;
    const wide = Math.abs(want) >= 0.98 && Math.abs(r.lean) > 0.85 && speed > 9;
    if (k.kick && !sliding && wide && t - kickT > 0.9) kickT = t;
    if (k.kick && t - kickT < 0.1) out.slide = true;
    const ahead = Math.min(at(need, s + speed * k.tuck * 0.5), at(need, s + speed * k.tuck)), pull = speed * speed * Math.abs(at(line.k, s)) / 9.81;
    out.tuck = k.tuck < 9 && !out.slide && (speed < 6 || (speed < ahead - 0.2 && pull < 0.7 && Math.abs(want) < 0.72));
    out.brake = false;
    return out;
  };
}

export interface Report {
  name: string; time: number; top: number; crashes: { cause: string; s: number; speed: number }[]; score: number; events: GameEvent[]; place: string;
  slideMetres: number; trace: string[]; offs: number;
}
export function ride(track: Road, ground: Ground, obstacles: Obstacle[], o: Partial<SessionOptions>, k: Skill, name = '', fps = 60, driverSeed = 1): Report {
  const session = createSession(track, ground, obstacles, { seed: 7, bots: 0, traffic: 0, gridIndex: 0, assist: 0.5, solo: true, ...o });
  const drive = createDriver(track, k, driverSeed), rep: Report = { name, time: NaN, top: 0, crashes: [], score: 0, events: [], place: '', slideMetres: 0, trace: [], offs: 0 };
  let mark = 0, off = false;
  const step = 1000 / fps, idle: Controls = { steer: 0, tuck: false, brake: false, slide: false };
  for (let clock = -500; clock < 900_000; clock += step) {
    const c = clock < 0 ? idle : drive(session, clock);
    for (const e of session.update(clock, c, [])) {
      rep.events.push(e);
      if (e.type === 'crash') rep.crashes.push({ cause: e.cause, s: Math.round(session.rider.s), speed: +(session.rider.crash?.speed ?? 0).toFixed(1) });
      if (e.type === 'slide_end') rep.slideMetres += e.metres;
    }
    const r = session.rider, o2 = r.surface === 'gravel' || r.surface === 'grass';
    if (o2 && !off) rep.offs++; off = o2;
    if (!Number.isFinite(r.x + r.y + r.z + r.yaw + r.speed + r.lean + r.board)) throw new Error(`not a number at ${clock}`);
    if (r.s >= mark) { rep.trace.push(`${mark}:${r.speed.toFixed(0)}`); mark += 100; }
    if (session.finished !== null) { rep.time = session.finished / 1000; break; }
  }
  const pl = session.place([]); rep.place = `${pl.place}/${pl.of}`; rep.top = session.topSpeed; rep.score = session.rider.score;
  return rep;
}
export const clockText = (s: number) => `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, '0')}`;
export const describe1 = (r: Report) => `${r.name.padEnd(9)} ${clockText(r.time)}  top ${r.top.toFixed(1)} m/s  slid ${r.slideMetres.toFixed(0)} m  off road ${r.offs}x  score ${r.score}  place ${r.place}  crashes ${r.crashes.length}${r.crashes.length ? ' ' + r.crashes.map(c => `${c.cause}@${c.s}(${c.speed})`).join(' ') : ''}`;

/** What a player adds in a fight: picks up crates, keeps off marked spots, swerves when bolts come, fires when locked, uses the skill when it is ready. */
export function createFighter(track: Road, k: Skill, seed = 1, o: { dodge?: boolean; shoot?: boolean; skill?: boolean } = {}) {
  const drive = createDriver(track, k, seed), seen = new Map<string, { t: number; side: number }>(); let flip = false;
  return (s: SessionPlus, clock: number): Controls => {
    const c = drive(s, clock), r = s.rider, a = s.arena; let lean = 0, away = 0; flip = !flip;
    const crate = a.crates.find(q => q.s > r.s + 3 && q.s < r.s + 45); if (crate) { const e = track.project(crate.x, crate.z, crate.s).d - r.d; if (Math.abs(e) > 0.3) lean = Math.sign(e) * 0.12; }
    if (o.dodge !== false) {
      for (const q of a.strikes) {
        const p = track.project(q.x, q.z, r.s + 10), far = p.s - r.s; if (far < 0 || far > 24 || Math.abs(p.d - r.d) > q.r + 0.7) continue;
        lean = (p.d > 1.3 ? -1 : 1) * 0.45;
      }
      for (const q of a.shots) if (q.kind === 'plasma' && q.to === 'me' && !seen.has(q.id)) seen.set(q.id, { t: clock, side: r.d > 1.5 ? -1 : 1 });
      for (const [, w] of seen) if (clock - w.t > 180 && clock - w.t < 560) away = w.side;
    }
    c.steer = away && !c.slide ? away * 0.9 : clamp(c.steer + (c.slide ? 0 : lean), -1, 1); c.fire = o.shoot !== false && flip && (a.lock?.hold ?? 0) >= 1; c.skill = o.skill !== false && flip && a.energy >= 1;
    return c;
  };
}

/** Looks for trouble: rides where the cars drive, changes his mind every few seconds, uses his skill as often as he likes and goes back on the road as soon as he can, or with `patient` only when the
 *  game puts him there. */
export function createRowdy(track: Road, seed = 1, patient = false) {
  const rnd = random(seed * 77 + 5), out: Controls = { steer: 0, tuck: false, brake: false, slide: false, skill: false }; let goal = -2, until = 0, skill = 0, ask = 0;
  return (s: SessionPlus, ms: number): Controls => {
    const r = s.rider; Object.assign(out, { steer: 0, tuck: false, brake: false, slide: false, skill: false }); if (r.crash) { if (ms > ask && !patient) { s.respawn(); ask = ms + 100; } return out; }
    if (ms > until) { until = ms + 1500 + 5000 * rnd(); const p = rnd(); goal = p < 0.45 ? -2.1 : p < 0.6 ? -1.2 : p < 0.75 ? -0.6 : p < 0.9 ? 0.4 : 1.8; }
    const road = track.at(r.s), e = wrap(Math.atan2(road.tx, road.tz) - r.yaw), v = Math.max(4, r.speed), look = 4 + v * 0.55, off = track.kappaAt(r.s + look / 2) * look * look / 2 + goal - r.d - Math.sin(e) * look;
    out.steer = clamp(2 * off / (look * look) * v * v / 10.4, -1, 1); const most = Math.sqrt(8 / Math.max(1e-4, Math.abs(track.kappaAt(r.s + v * 0.9)))); out.slide = v > most + 1; out.brake = !out.slide && v > most - 1; out.tuck = !out.brake && !out.slide && v < Math.min(most - 3, 24);
    if (ms > skill) { skill = ms + 1200 + 2500 * rnd(); s.charge(1000); out.skill = true; if (rnd() < 0.6) out.steer = rnd() < 0.7 ? -1 : 1; }
    return out;
  };
}
