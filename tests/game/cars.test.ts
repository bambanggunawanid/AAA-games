/** As long as nobody falls nothing drawn of him gets into a car: rivals and aliens swerve, whoever cannot be hit is pushed aside, other players are drawn beside it, and the lens moves over.
 *  Judged by what is really drawn, see steel.ts. */
import { beforeAll, describe, expect, it, vi } from 'vitest';
import { RiderFlags as F, type RiderNetState } from '../../src/net/types.ts';
import type { CarView, RiderState, SessionOptions } from '../../src/game/types.ts';
import { createBots, newNetState } from '../../src/game/bots.ts';
import { createChaseCamera } from '../../src/game/camera.ts';
import { createFilm } from '../../src/game/film.ts';
import { exactly, follow, into, look, newShape, reach, reshape, skin, stand, wall } from '../../src/game/manners.ts';
import { random, wrap } from '../../src/game/math.ts';
import { createHazards } from '../../src/game/obstacles.ts';
import { characterOf, type GearId } from '../../src/game/roster.ts';
import { createSession, type SessionPlus } from '../../src/game/session.ts';
import type { Shapes } from '../../src/game/shapes.ts';
import { newCar } from '../../src/game/traffic.ts';
import { createPlayback } from '../../src/net/playback.ts';
import { createRowdy } from './drivers.ts';
import { act, still } from './plain.ts';
import { carShapes, createStage, deepIn, drawable, load, stateOf } from './steel.ts';
import { made, madeGround, real, realGround, realThings } from './world.ts';

vi.setConfig({ testTimeout: 120_000, hookTimeout: 60_000 });   // whole races, on a machine that may be busy

/** Metres of him that may be in the paint: three centimetres nobody sees, and two for the grid. Hands may have a finger tip more. */
const SEEN = 0.05, FINGER = 0.07;
const track = real ?? made, ground = realGround ?? madeGround, things = createHazards(realThings), FRAME = 1000 / 60, STILL = { ...still, brake: true };
/** The exact shapes, as in the game. */
let shapes: Shapes; beforeAll(async () => { shapes = await carShapes(); reshape(exactly(shapes)); });
const open = (o: Partial<SessionOptions>): SessionPlus => createSession(track, ground, things, { seed: 1, bots: 0, traffic: 2, gridIndex: 0, assist: 0.5, solo: true, skills: true, gear: gearOf(o.who ?? 0), shapes, ...o });
const gearOf = (who: number) => characterOf(who).gears[0];
/** A place seen from a car: metres to its left, where riders pass, and ahead of its middle. */
const from = (c: CarView, o: { x: number; z: number }) => { const sy = Math.sin(c.yaw), cy = Math.cos(c.yaw), dx = o.x - c.x, dz = o.z - c.z; return { x: dx * cy - dz * sy, z: dx * sy + dz * cy }; };
const beside = (c: CarView, o: { x: number; z: number }, wide = 2.6, long = 4.4) => { const q = from(c, o); return Math.abs(q.x) < wide && Math.abs(q.z) < long; };

describe('rivals and aliens', () => {
  const field = (aliens: boolean): Partial<SessionOptions> => ({ solo: false, ...(aliens ? { mode: 1, bots: 7 } : { mode: 0, bots: 11 }) }), offset = (o: RiderNetState) => track.project(o.x, o.z, o.s).d;
  it.each([false, true])('leave every car more room than their arms are long, in whole races (aliens: %s)', aliens => {
    let passes = 0, least = 9, most = 0, quick = 0, edge = 9, near = 9;
    for (const seed of [1, 2, 3, 4]) {
      const s = open({ seed, ...field(aliens) }), n = s.bots.length, plain = createBots(track, seed, n, aliens), o = newNetState(), was = new Float64Array(n), met = new Set<string>();
      const end = Math.max(...s.bots.map((_, i) => plain.finishMs(i)));
      for (let ms = FRAME; ms < end; ms += FRAME) {
        s.update(ms, still, []);
        for (let i = 0; i < n; i++) {
          const p = s.bots[i].state, d = offset(p), by = d - offset(plain.at(i, ms, o)); if (by < -0.002) throw new Error(`rival ${i} goes toward the cars at ${ms}`);
          most = Math.max(most, by); if (ms > 100) quick = Math.max(quick, Math.abs(by - was[i]) * 1000 / FRAME); was[i] = by; if (ms > 15_000) edge = Math.min(edge, track.halfWidth(p.s, 1) - d);
          for (const c of s.cars) if (Math.abs(c.s - p.s) < 6) { const q = from(c, p); if (Math.abs(q.z) < 3.4) { least = Math.min(least, q.x); met.add(`${i} ${c.id}`); } }
          for (let k = 0; k < i; k++) near = Math.min(near, Math.hypot(p.x - s.bots[k].state.x, p.z - s.bots[k].state.z));
        }
      }
      passes += met.size;
    }
    console.log(`  ${passes} times a car passed one of the ${aliens ? 'aliens' : 'rivals'}, nearest ${least.toFixed(2)} m from middle to middle; aside at most ${most.toFixed(2)} m, at ${quick.toFixed(1)} m/s; ${edge.toFixed(2)} m to the edge, ${near.toFixed(2)} m between two of them`);
    expect(passes).toBeGreaterThan(200); expect(least).toBeGreaterThan(aliens ? 2.15 : 2.05); expect(most).toBeGreaterThan(0.4); expect(most).toBeLessThan(1); expect(quick).toBeLessThan(2.4); expect(edge).toBeGreaterThan(0.6); expect(near).toBeGreaterThan(0.85);
  });
  it('begin in time, turn into it, and come back', () => {
    const s = open({ ...field(false) }), n = s.bots.length, plain = createBots(track, 1, n), o = newNetState(), began = new Map<string, number>(), late = new Set<string>(); let met = 0, turned = 0, back = 0;
    for (let ms = FRAME; ms < 200_000; ms += FRAME) {
      s.update(ms, still, []);
      for (let i = 0; i < n; i++) for (const c of s.cars) {
        const p = s.bots[i].state, gap = c.s - p.s, key = `${i} ${c.id}`; if (Math.abs(gap) > 66) continue; const line = offset(plain.at(i, ms, o)), by = offset(p) - line;
        if (gap > 0 && gap < 60 && line > 0.15) late.add(key);                                       // came over to the cars only when one was there
        if (gap > 0 && by > 0.05 && !began.has(key)) began.set(key, ms);
        if (Math.abs(gap) < 0.6 && by > 0.3 && began.has(key) && !late.has(key)) { met++; expect(ms - began.get(key)!).toBeGreaterThan(1200); }
        if (gap > 20 && gap < 40 && by > 0.15 && by < 0.4 && wrap(p.yaw - o.yaw) < -0.004) turned++;
        if (gap < -61 && s.cars.every(k => k === c || Math.abs(k.s - p.s) > 80)) { back++; expect(Math.abs(by)).toBeLessThan(0.1); }
      }
    }
    expect(met).toBeGreaterThan(2); expect(turned).toBeGreaterThan(20); expect(back).toBeGreaterThan(100);
  });
  it('are in the same place for everybody, at any frame rate and for whoever comes late, also in the middle of a swerve', () => {
    for (const aliens of [false, true]) {
      const o = { seed: 3, ...field(aliens) }, plain = createBots(track, 3, o.bots!, aliens), b = newNetState(), all = [[60, 0], [23, 0], [144, 0], [60, 40]].map(([fps, late]) => ({ fps, late, s: open({ ...o, lateMs: late * 1000 }) })); let swerving = 0;
      for (let sec = 1; sec < 90; sec++) {
        for (const a of all) if (sec > a.late) for (let i = 1; i <= a.fps; i++) a.s.update((sec - 1 + i / a.fps) * 1000, still, []);
        const first = all[0].s.bots.map(p => ({ ...p.state })); first.forEach((p, i) => { plain.at(i, sec * 1000, b); if (Math.hypot(p.x - b.x, p.z - b.z) > 0.2) swerving++; });
        for (const a of all) if (sec > a.late) expect(a.s.bots.map(p => p.state)).toEqual(first);
      }
      expect(swerving).toBeGreaterThan(20);
    }
  });
  it('are met where they are drawn', () => {
    let pushes = 0, aside = 0; for (let seed = 1; seed < 6; seed++) {
      const s = open({ seed, who: 2, bots: 11, solo: false, skills: false }), plain = createBots(track, seed, 11), o = newNetState();
      for (let ms = FRAME; ms < 130_000 && s.finished === null; ms += FRAME) {
        // always after the next one down the road
        const r = s.rider, gap = (b: { state: RiderNetState }) => { const g = b.state.s - r.s; return g > -1 ? g : 999; }, b = s.bots.reduce((p, q) => (gap(q) < gap(p) ? q : p)).state, near = Math.abs(b.s - r.s) < 30, p = track.at(r.s + Math.max(4, near ? b.s - r.s : 0));
        const d = near ? offset(b) : 1, e = wrap(Math.atan2(p.x - p.tz * d - r.x, p.z + p.tx * d - r.z) - r.yaw), most = Math.sqrt(8 / Math.max(1e-4, Math.abs(track.kappaAt(r.s + r.speed * 0.9)))); if (r.crash) s.respawn();
        const events = s.update(ms, act({ steer: Math.max(-1, Math.min(1, -e * 4)), tuck: r.speed < most - 2, brake: r.speed > most, slide: r.speed > most + 3 }), []);
        if (!events.some(x => x.type === 'bump')) continue; const by = s.bots.map(q => Math.hypot(q.state.x - s.rider.x, q.state.z - s.rider.z)), i = by.indexOf(Math.min(...by)); if (by[i] > 2) continue;
        pushes++; expect(by[i]).toBeGreaterThan(0.6); plain.at(i, ms, o); if (Math.hypot(o.x - s.bots[i].state.x, o.z - s.bots[i].state.z) > 0.2) aside++;
      }
    }
    expect(pushes).toBeGreaterThan(30); expect(aside).toBeGreaterThan(2);
  });
  it('do it in the title film as well', () => {
    const film = createFilm(track, ground, 5); let met = 0;
    for (let i = 0; i < 60 * 240; i++) { film.update(1 / 60); for (const c of film.cars) for (const r of film.riders) if (beside(c, r.state, 5, 3.4)) { met++; expect(from(c, r.state).x).toBeGreaterThan(2.05); } }
    expect(met).toBeGreaterThan(50);
  });
});

describe('whoever cannot be hit just now', () => {
  /** Rides at `lane` until a car is `gap` metres ahead. */
  const meet = (who: number, seed: number, gap: number, lane = 1.7): { s: SessionPlus; ms: number } | null => {
    const s = open({ who, seed }), hold = (r: RiderState) => {
      const p = track.at(r.s + 8 + r.speed * 0.4), e = wrap(Math.atan2(p.x - p.tz * lane - r.x, p.z + p.tx * lane - r.z) - r.yaw), most = Math.sqrt(7 / Math.max(1e-4, Math.abs(track.kappaAt(r.s + r.speed))));
      return act({ steer: Math.max(-1, Math.min(1, -e * 3)), slide: r.speed > most + 2, tuck: r.speed < 7 });
    };
    for (let ms = FRAME; ms < 90_000; ms += FRAME) {
      s.update(ms, hold(s.rider), []); const r = s.rider; if (r.crash) s.respawn();
      else if (ms > 14_000 + seed * 900 && r.surface === 'asphalt' && !(r.flags & F.Ghost) && r.speed > 8 && s.cars.some(c => c.s - r.s > gap - 1.5 && c.s - r.s < gap)) return { s, ms };
    }
    return null;
  };
  /** Knees and chest of the own rider in the drawn cars. */
  const overlap = (s: SessionPlus) => { const r = s.rider; let most = 0; for (const c of s.cars) if (beside(c, r)) most = Math.max(most, deepIn(c, r.x, r.y + 0.6, r.z), deepIn(c, r.x, r.y + 1.1, r.z)); return most; };
  beforeAll(async () => { if (drawable) await load(); });

  it.skipIf(!drawable)('comes back to a free place, and is pushed aside when he steers into a car within the next second and a half', () => {
    let backs = 0, met = 0; for (const gap of [3, 8, 14, 22, 32]) for (let seed = 1; seed < 9; seed++) for (const steer of [0, -1]) {
      const at = meet(0, seed, gap); if (!at) continue; const { s } = at; let { ms } = at; s.respawn(); s.update(ms += FRAME, still, []); expect(s.rider.speed).toBeLessThan(5); expect(s.rider.d).toBeGreaterThan(0.7); backs++;
      for (const to = ms + (steer ? 1400 : 2000); ms < to;) {
        expect(s.update(ms += FRAME, act({ steer }), []).some(x => x.type === 'crash')).toBe(false); expect(overlap(s)).toBe(0); if (s.cars.some(c => beside(c, s.rider, 1.9))) met++;
        if (!steer) for (const c of s.cars) if (beside(c, s.rider, 9, 3.4)) expect(from(c, s.rider).x).toBeGreaterThan(2);
      }
    }
    expect(backs).toBeGreaterThan(40); expect(met).toBeGreaterThan(20);
  });
  it.skipIf(!drawable)('dashes and blinks along a car, never through it or into it', () => {
    let uses = 0, met = 0; for (const who of [3, 6]) for (const gap of [6, 8, 12, 18]) for (let seed = 1; seed < 4; seed++) for (const steer of [-1, 0, 1]) for (const lane of [1.7, -0.2, -1.1]) {
      const at = meet(who, seed, gap, lane); if (!at) continue; const { s } = at; let { ms } = at; s.charge(1000); s.update(ms += FRAME, act({ steer }), []); uses++;
      for (const to = ms + 420; ms < to;) {
        const e = s.update(ms += FRAME, act({ steer, skill: true }), []); expect(e.filter(x => x.type === 'crash').map(() => `${who} ${gap} ${seed} ${steer} ${lane}`)).toEqual([]);
        expect(overlap(s)).toBe(0); if (s.cars.some(c => beside(c, s.rider, 1.9))) met++;
      }
    }
    expect(uses).toBeGreaterThan(150); expect(met).toBeGreaterThan(20);
  });
  it.skipIf(!drawable)('flies over a car only where he is above it', () => {
    let over = 0, uses = 0; for (const gap of [14, 20, 28, 36, 44]) for (let seed = 1; seed < 9; seed++) {
      const at = meet(5, seed, gap, -1.4); if (!at || at.s.rider.crash) continue; const { s } = at; let { ms } = at; s.charge(1000); uses++;
      for (const to = ms + 2300; ms < to && !s.rider.crash;) {
        s.update(ms += FRAME, act({ skill: true }), []); const r = s.rider; if (r.crash) break;
        expect(overlap(s)).toBe(0); for (const c of s.cars) if (beside(c, r, 0.9, 2.2)) { over++; expect(r.y - c.y).toBeGreaterThan(0.8); }
      }
    }
    expect(uses).toBeGreaterThan(20); expect(over).toBeGreaterThan(5);
  });
  it.skipIf(!drawable)('waits beside the lane of the cars when he comes late, and is not found in a car after a pause', () => {
    let met = 0; for (const gridIndex of [0, 1, 4, 5]) {
      const s = open({ seed: 2, solo: false, gridIndex, lateMs: 59_000 });
      for (let ms = 13_000; ms < 58_000; ms += FRAME) { s.update(ms, still, []); expect(s.rider.speed).toBe(0); for (const c of s.cars) if (beside(c, s.rider, 9)) { met++; expect(from(c, s.rider).x).toBeGreaterThan(2); } }
    }
    expect(met).toBeGreaterThan(50);
    let woke = 0; for (let seed = 1; seed < 9; seed++) {
      const at = meet(0, seed, 60, -1.9); if (!at) continue; const { s } = at; let { ms } = at, to = 0; const here = s.rider.s;
      for (let i = 0; i < s.traffic.count && !to; i++) for (let t = ms + 5000; t < ms + 60_000; t += 50) if (Math.abs(s.traffic.where(i, t) - here - 0.3) < 0.5) { to = t; break; }
      if (!to) continue; woke++;
      for (ms = to; ms < to + 900; ms += FRAME) { expect(s.update(ms, still, []).some(e => e.type === 'crash')).toBe(false); expect(overlap(s)).toBe(0); }
    }
    expect(woke).toBeGreaterThan(3);
  });
});

describe.skipIf(!drawable)('what is drawn', () => {
  beforeAll(load);

  it('the shape that everybody keeps away from is that of the drawn cars', () => {
    for (const kind of ['wagon', 'van', 'pickup'] as const) {
      const c = { ...newCar(), kind }, first = (hit: (at: number) => boolean) => { let at = 3; while (at > 0 && !hit(at)) at -= 0.01; return at; };
      expect(deepIn(c, 0, 0.8, 0.2)).toBeGreaterThan(0.5); expect(deepIn(c, 0, 0.1, 0.2)).toBeGreaterThan(0.5); expect(deepIn(c, 0, 2.3, 0)).toBe(0);
      for (const side of [-1, 1]) {
        for (const y of [0.35, 0.5, 0.7, 0.85]) for (const z of [-1.9, -1, 0, 0.9, 1.6]) expect(Math.abs(first(x => deepIn(c, x * side, y, z) > 0) - first(x => skin(kind, x * side, y, z) <= 0)), `${kind}, flank at ${z}, ${y} up`).toBeLessThan(0.12);
        for (const x of [0, 0.4]) expect(Math.abs(first(z => deepIn(c, x, 0.45, z * side) > 0) - first(z => skin(kind, x, 0.45, z * side) <= 0)), `${kind}, ${side > 0 ? 'nose' : 'tail'}`).toBeLessThan(0.15);
      }
    }
  });
  it('another shape takes the place of that one everywhere at once', () => {
    const c = newCar(), was = skin; look(c); const w = wall(1, 1.2, 0.6, 0); expect(w).toBeLessThan(0);
    reshape((_, x, y, z) => was('van', x, y, z) - 0.5); expect(skin('wagon', 1.3, 0.6, 0)).toBeLessThan(0); expect(wall(1, 1.2, 0.6, 0)).toBeGreaterThan(w + 0.3); reshape(was); expect(wall(1, 1.2, 0.6, 0)).toBe(w);
  });
  it.each([[0, 0], [2, 0], [3, 1], [5, 2], [7, 3], [0, 1], [2, 1]] as [number, GearId][])('the figure that meets cars is as wide as the body that is drawn, through a ride with everything in it (who %i on %i)', (who, gear) => {
    const s = open({ who, gear }), stage = createStage(track), drive = createRowdy(track, 1), shape = newShape(who), c = newCar(), seen = new Set<string>(); let short = 0, over = 0, wide = 0, n = 0, what = '';
    for (let i = 1; i < 60 * 90; i++) {
      s.update(i * FRAME, drive(s, i * FRAME), []); const r = s.rider; stage.draw([{ id: 'me', who, gear, state: r, hero: true }], 1 / 60, []); follow(shape, r, 1 / 60); if (r.crash || i < 60 * 14 || i % 2) continue;
      // seen from a car that stands on the road just as he does and points where he goes
      const sy = Math.sin(r.yaw), cy = Math.cos(r.yaw); c.x = r.x; c.y = r.y; c.z = r.z; c.yaw = r.yaw; c.pitch = Math.atan2(-(sy * r.nx + cy * r.nz), r.ny); c.roll = Math.atan2(r.nz * sy - r.nx * cy, r.ny / Math.cos(c.pitch));
      look(c); stand(r, gear, shape); let left = 0, right = 0; stage.each('me', (x, y, z, arm) => { if (arm) return; const q = into(x, y, z); if (q.x > left) left = q.x; else if (-q.x > right) right = -q.x; });
      if (r.push >= 0) seen.add('pushes'); if (r.slide > 0.9) seen.add('slides'); if (r.brake > 0.9) seen.add('brakes'); if (r.crouch > 0.9) seen.add('tucks'); if (Math.abs(r.lean) > 0.8) seen.add('leans');
      for (const more of [reach(1) - left, reach(-1) - right]) {
        if (-more > short) { short = -more; what = `lean ${r.lean.toFixed(2)}, crouch ${r.crouch.toFixed(2)}, slide ${r.slide.toFixed(2)}, board ${r.board.toFixed(2)}, brake ${r.brake.toFixed(1)}, push ${r.push.toFixed(1)}`; }
        if (-more > 0.03) over++; wide += more; n++;
      }
    }
    console.log(`  ${characterOf(who).name} on ${gear}: at most ${(short * 100).toFixed(1)} cm too narrow (${what}), more than 3 cm in ${over} of ${n}; ${(wide / n * 100).toFixed(1)} cm too wide on average; ${[...seen].join(', ')}`);
    expect(n).toBeGreaterThan(2000); expect(seen.size).toBeGreaterThan(gear === 0 ? 3 : 2); expect(over / n).toBeLessThan(0.03); expect(short, what).toBeLessThan(0.1); expect(wide / n).toBeLessThan(0.12);
  });

  it.each([[0, 1], [2, 2], [3, 1], [5, 2], [6, 1]])('nothing of a rowdy rider gets into a car while he rides, dashes, blinks or leaps (who %i, seed %i)', (who, seed) => {
    const s = open({ who, seed }), gear = gearOf(who), stage = createStage(track), drive = createRowdy(track, seed), states = new Set<string>();
    let pictures = 0, body = 0, arms = 0, where = '', hits = 0, brushes = 0;
    for (let ms = FRAME; ms < 180_000 && s.finished === null; ms += FRAME) {
      for (const e of s.update(ms, drive(s, ms), [])) { if (e.type === 'crash' && e.cause === 'car') hits++; if (e.type === 'bump' && s.cars.some(c => beside(c, s.rider, 1.8))) brushes++; }
      const r = s.rider; if (r.crash || !s.cars.some(c => Math.hypot(c.x - r.x, c.z - r.z) < 40)) continue;
      stage.draw([{ id: 'me', who, gear, state: r, hero: true }], 1 / 60, s.cars); if (!s.cars.some(c => beside(c, r))) continue;
      const d = stage.inside('me', r, s.cars); pictures++; states.add(r.flags & F.Ghost ? 'ghost' : 'riding');
      if (Math.max(d.body, d.arms) > Math.max(body, arms)) where = `at ${(ms / 1000).toFixed(2)} s, lean ${r.lean.toFixed(2)}, crouch ${r.crouch.toFixed(2)}, slide ${r.slide.toFixed(2)}`;
      body = Math.max(body, d.body); arms = Math.max(arms, d.arms);
    }
    console.log(`  ${characterOf(who).name}: ${pictures} pictures beside a car, hit ${hits} times, brushed ${brushes}; deepest ${(body * 100).toFixed(1)} cm, arms ${(arms * 100).toFixed(1)} cm ${where}`);
    expect(pictures).toBeGreaterThan(100); expect(hits).toBeGreaterThan(2); expect(states.has('riding')).toBe(true); expect(body, where).toBeLessThan(SEEN); expect(arms, where).toBeLessThan(FINGER);
  });
  it('spread arms fold beside a car before it is there, and open again', () => {
    for (const who of [0, 2, 3, 5, 6, 7]) for (const kind of ['wagon', 'van', 'pickup'] as const) for (const side of [1, -1]) {
      const gear = gearOf(who), stage = createStage(), r = stateOf({ brake: 1, flags: F.Braking, speed: 14, vz: 14 }), c = { ...newCar(), kind, yaw: Math.PI, speed: 12, x: side * (kind === 'wagon' ? 1.45 : 1.34) };
      const draw = (cars: CarView[]) => { r.z += r.vz / 60; stage.draw([{ id: 'me', who, gear, state: r, hero: true }], 1 / 60, cars); }, wide = () => { let x = 0; stage.each('me', (a, _, __, arm) => { if (arm) x = Math.max(x, a * side); }); return x; };
      for (let i = 0; i < 30; i++) draw([]); const spread = wide(); expect(spread).toBeGreaterThan(0.5); c.z = r.z + 30; let arms = 0, body = 0, jump = 0, was = spread;
      for (let i = 0; i < 150; i++) { c.z -= c.speed / 60; draw([c]); const d = stage.inside('me', r, [c]), w = wide(); arms = Math.max(arms, d.arms); body = Math.max(body, d.body); jump = Math.max(jump, Math.abs(w - was)); was = w; }
      expect([who, kind, side, arms < FINGER, body < SEEN], `arms ${arms.toFixed(2)}, body ${body.toFixed(2)}`).toEqual([who, kind, side, true, true]);
      expect(jump, `${who} ${kind}`).toBeLessThan(0.22); expect(Math.abs(wide() - spread)).toBeLessThan(0.06);
    }
  });
  it('another player is drawn beside a car that he has hit on his own screen, without a jerk, until his fall arrives', () => {
    let pictures = 0, body = 0, arms = 0, where = '', moved = 0, plain = 0, step = 0, news = 0;
    for (const [who, seed] of [[0, 1], [2, 4], [5, 5], [6, 3]]) {
      const gear = gearOf(who), his = open({ who, seed, solo: false }), mine = open({ seed, solo: false }), drive = createRowdy(track, seed), play = createPlayback(), rnd = random(seed), out = newNetState(), stage = createStage(track);
      const mail: { at: number; s: RiderNetState }[] = [], you = (state: RiderNetState) => ({ id: 'you', name: 'you', bot: false, state }); let sent = -99, last = 0, lay = false, off: { x: number; z: number; ms: number } | null = null;
      for (let ms = FRAME; ms < 150_000 && his.finished === null; ms += FRAME) {
        // his states travel 50 to 90 ms
        his.update(ms, drive(his, ms), []); if (ms - sent >= 48) { sent = ms; last = Math.max(last, ms + 50 + 40 * rnd()); mail.push({ at: last, s: { ...his.rider } }); }
        while (mail.length && mail[0].at <= ms) play.push([mail.shift()!.s], ms);
        const st = play.sample(ms, out, 0); mine.update(ms, STILL, st ? [you(st)] : []); if (!st) continue;
        const o = mine.beside(you(st), gear), down = (st.flags & F.Crashed) !== 0; if (o === st) plain++; else moved++;
        // how much farther aside from one picture to the next; a blink or a new start is a jump by itself
        const to = st.flags & F.Ghost || (lay && !down) ? null : { x: o.x - st.x, z: o.z - st.z, ms }; if (off && to && ms - off.ms < 20) step = Math.max(step, Math.hypot(to.x - off.x, to.z - off.z)); off = to; lay = down;
        // whoever has a new start is where he says, not on the far side of a car
        if (!down) for (const c of mine.cars) if (beside(c, st, 4, 3) && from(c, st).x > 2.2) { news++; expect(from(c, o).x).toBeGreaterThan(2); }
        if (down || !mine.cars.some(c => Math.hypot(c.x - o.x, c.z - o.z) < 40)) continue; stage.draw([{ id: 'you', who, gear, state: o }], 1 / 60, mine.cars); if (!mine.cars.some(c => beside(c, o))) continue;
        const d = stage.inside('you', o, mine.cars); pictures++; if (Math.max(d.body, d.arms) > Math.max(body, arms)) where = `who ${who} at ${(ms / 1000).toFixed(2)} s`; body = Math.max(body, d.body); arms = Math.max(arms, d.arms);
      }
    }
    console.log(`  ${pictures} pictures beside a car, moved aside in ${moved} of ${moved + plain}; deepest ${(body * 100).toFixed(1)} cm, arms ${(arms * 100).toFixed(1)} cm ${where}; at most ${(step * 100).toFixed(0)} cm farther aside from one picture to the next`);
    expect(pictures).toBeGreaterThan(400); expect(moved).toBeGreaterThan(100); expect(plain).toBeGreaterThan(moved * 5); expect(news).toBeGreaterThan(20); expect(step).toBeLessThan(0.3); expect(body, where).toBeLessThan(SEEN); expect(arms, where).toBeLessThan(FINGER);
  });
});

describe.skipIf(!drawable)('the camera', () => {
  beforeAll(load);
  type Place = { x: number; y: number; z: number };
  const AROUND = [[0, 0, 0], [0.15, 0, 0], [-0.15, 0, 0], [0, 0.15, 0], [0, -0.15, 0], [0, 0, 0.15], [0, 0, -0.15]], SIGHT = Array.from({ length: 15 }, (_, i) => (i + 1) / 16), CALM = { fovScale: 1, shake: 0, reduced: true };
  /** Is the lens, or anything a hand's width around it, inside a car? */
  const cut = (p: Place, cars: readonly CarView[]) => cars.some(c => Math.hypot(c.x - p.x, c.z - p.z) < 5 && AROUND.some(([x, y, z]) => deepIn(c, p.x + x, p.y + y, p.z + z) > 0));
  const hides = (p: Place, r: Place, cars: readonly CarView[]) => cars.some(c => Math.hypot(c.x - p.x, c.z - p.z) < 9 && SIGHT.some(f => deepIn(c, p.x + (r.x - p.x) * f, p.y + (r.y + 0.5 - p.y) * f, p.z + (r.z - p.z) * f) > 0));
  it('stays out of every car behind a rider who hugs them, and gives way without a jerk', () => {
    let near = 0, jerk = 0, off = 0, turn = 0; const wrapped = (a: number) => Math.atan2(Math.sin(a), Math.cos(a)); for (const [who, seed] of [[0, 1], [1, 2], [6, 3]]) {
      const s = open({ who, seed }), drive = createRowdy(track, seed), cam = createChaseCamera(track, ground, things, s.traffic), blind = createChaseCamera(track, ground, things); let x = 0, z = 0, by = 0;
      for (let ms = FRAME; ms < 200_000 && s.finished === null; ms += FRAME) {
        s.update(ms, drive(s, ms), []); const r = s.rider, p = cam.update(1 / 60, r, CALM), q = blind.update(1 / 60, r, CALM); expect(cut(p, s.cars), `${ms}`).toBe(false); if (s.cars.some(c => beside(c, p, 2.2))) near++;
        // only what cars make it do: compared with a camera that knows of none
        if (!cam.cut && !r.crash) jerk = Math.max(jerk, Math.hypot(p.x - q.x - x, p.z - q.z - z)); x = p.x - q.x; z = p.z - q.z;
        // however far aside it goes, he stays well within the picture, and the view does not whip round after him
        const way = Math.atan2(p.tx - p.x, p.tz - p.z), more = wrapped(way - Math.atan2(q.tx - q.x, q.tz - q.z)); if (!r.crash) off = Math.max(off, Math.abs(wrapped(Math.atan2(r.x - p.x, r.z - p.z) - way))); if (!cam.cut && !r.crash) turn = Math.max(turn, Math.abs(more - by)); by = more;
      }
    }
    console.log(`  the lens had a car beside it in ${near} pictures, moved at most ${(jerk * 100).toFixed(0)} cm in one because of it and turned at most ${(turn * 57.3).toFixed(1)} degrees; he was at most ${(off * 57.3).toFixed(0)} degrees from its middle`);
    expect(near).toBeGreaterThan(100); expect(jerk).toBeLessThan(0.35); expect(turn * 57.3).toBeLessThan(5); expect(off * 57.3).toBeLessThan(30);
  });
  it('circles somebody who lies on or beside the road: no car drives through it or between them, and it never leaps', () => {
    const s = open({}), c = newCar(), cars: CarView[] = [], when = (i: number, at: number, gap: number) => { for (let t = 20_000; t < 400_000; t += 200) { const q = s.traffic.where(i, t); if (q > at && q < at + gap) return t; } return -1; };
    let views = 0, hidden = 0, falls = 0, quick = 0;
    for (const d of [-5, -3.8, -0.6, 0.6, 1.4, 2.6]) for (let i = 0; i < 24; i += 2) for (const turn of [-0.8, 0, 0.8]) for (const gap of [12, 30]) {
      // he falls when one car is that far down the road
      const at = 300 + i * 150, p = track.at(at), l = 1 / Math.hypot(p.tx, p.tz), t = when(i % s.traffic.count, at, gap); if (t < 0) continue; falls++;
      const r = stateOf({ t, s: at, d, x: p.x - p.tz * l * d, y: track.surfaceY(at, d), z: p.z + p.tx * l * d, yaw: Math.atan2(p.tx, p.tz) + turn }), cam = createChaseCamera(track, ground, things, s.traffic);
      let { x, z } = cam.update(1 / 60, r, CALM); const crash = r.crash = { cause: 'car' as const, time: 0, speed: 10, x: r.x, y: r.y, z: r.z }; r.flags = F.Crashed;
      for (let k = 0; k < 60 * 4; k++) {
        r.t += FRAME; crash.time += 1 / 60; const q = cam.update(1 / 60, r, CALM); quick = Math.max(quick, Math.hypot(q.x - x, q.z - z) * 60); x = q.x; z = q.z;
        cars.length = 0; for (let j = 0; j < s.traffic.count; j++) if (Math.abs(s.traffic.where(j, r.t) - at) < 15 && s.traffic.pose(j, r.t, c)) cars.push({ ...c });
        expect(cut(q, cars), `lying at ${at}, ${d}`).toBe(false); if (cars.length) { views++; if (hides(q, r, cars)) hidden++; }
      }
    }
    console.log(`  ${falls} falls, ${views} pictures with a car near, one between lens and rider in ${hidden}; the lens moved at most at ${quick.toFixed(0)} m/s`);
    expect(falls).toBeGreaterThan(200); expect(views).toBeGreaterThan(20_000); expect(hidden / views).toBeLessThan(0.01); expect(quick).toBeLessThan(20);
  });
});
