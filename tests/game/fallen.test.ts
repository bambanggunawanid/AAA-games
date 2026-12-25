/** Falls in the game itself, judged by what is really drawn (steel.ts): nobody who lies there or flies is ever inside a car, on his own screen or on that of others, and a fall begins in the pose of the picture before. */
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import { RiderFlags as F, type RiderNetState } from '../../src/net/types.ts';
import type { CarView, GameEvent, SessionOptions } from '../../src/game/types.ts';
import { newNetState } from '../../src/game/bots.ts';
import { createChaseCamera } from '../../src/game/camera.ts';
import { LIMITS } from '../../src/game/fall.ts';
import { blowOf, createFalls, rehearse } from '../../src/game/fallen.ts';
import { exactly, reshape } from '../../src/game/manners.ts';
import { random } from '../../src/game/math.ts';
import { createHazards } from '../../src/game/obstacles.ts';
import { characterOf, type GearId } from '../../src/game/roster.ts';
import { createSession, type SessionPlus } from '../../src/game/session.ts';
import type { Shapes } from '../../src/game/shapes.ts';
import { newCar } from '../../src/game/traffic.ts';
import { STEP_MS, T } from '../../src/game/tuning.ts';
import { createPlayback } from '../../src/net/playback.ts';
import { createRowdy } from './drivers.ts';
import { act, still } from './plain.ts';
import { carShapes, createStage, deepIn, drawable, load } from './steel.ts';
import { made, madeGround, real, realGround, realThings } from './world.ts';

vi.setConfig({ testTimeout: 180_000, hookTimeout: 60_000 });   // whole races, on a machine that may be busy

/** Metres of him that may be in the paint: three centimetres nobody sees, and two for the grid that says so. */
const SEEN = 0.05, FRAME = 1000 / 60, track = real ?? made, ground = realGround ?? madeGround, things = createHazards(realThings), gearOf = (who: number) => characterOf(who).gears[0];
let shapes: Shapes;
type Drawn = ReturnType<typeof createStage>;
const open = (o: Partial<SessionOptions>, stage?: Drawn): SessionPlus => createSession(track, ground, things, { seed: 1, bots: 0, traffic: 2, gridIndex: 0, assist: 0.5, solo: true, skills: true, gear: gearOf(o.who ?? 0), shapes, figure: stage?.figure, ...o });
const boardOf = (s: SessionPlus, id: string) => { const p = s.fallen(id)?.pose.p; return p ? { x: p[39], z: p[41] } : undefined; };
beforeAll(async () => { shapes = await carShapes(); reshape(exactly(shapes)); if (drawable) await load(); });

it('the falls beforehand, which nobody sees, come to an end and have run through real hits', () => {
  const dry = rehearse(track, ground, things, shapes); let n = 0, r = dry.next(); while (!r.done) { n++; r = dry.next(); } expect(n).toBe(12 * 61); expect(r.value).toBeGreaterThan(7);
});

it('whoever a car throws stays in the picture of an upright window, too, however far the lens goes aside for the car', () => {
  const s = open({ seed: 2 }), drive = createRowdy(track, 2, true), views = [16 / 9, 3 / 4, 9 / 16].map(aspect => ({ aspect, cam: createChaseCamera(track, ground, things, s.traffic), pictures: 0, gone: 0 })); let hit = false;
  for (let ms = FRAME; ms < 180_000 && s.finished === null; ms += FRAME) {
    for (const e of s.update(ms, drive(s, ms), [])) if (e.type === 'crash') hit = e.cause === 'car'; else if (e.type === 'reset') hit = false; const at = s.fallen('me')?.fall.mid;
    for (const v of views) {
      const p = v.cam.update(1 / 60, s.rider, { fovScale: 1, shake: 0, reduced: false, aspect: v.aspect }); if (!hit || !at) continue; const a = Math.atan2(at[0] - p.x, at[2] - p.z) - Math.atan2(p.tx - p.x, p.tz - p.z);
      v.pictures++; if (Math.abs(Math.atan2(Math.sin(a), Math.cos(a))) > Math.atan(Math.tan(p.fov / 2) * v.aspect)) v.gone++;
    }
  }
  for (const v of views) { expect(v.pictures).toBeGreaterThan(400); expect([v.aspect, v.gone / v.pictures]).toEqual([v.aspect, expect.closeTo(0, 1.7)]); }
});

/** Everybody's animation begins at a moment of its own, and out of the pose of that moment he falls. Here it is the same one every time, or a test would fail once in a hundred runs and nobody could look at it. */
const chance = Math.random; beforeEach(() => { Math.random = random(7); }); afterEach(() => { Math.random = chance; });

describe.skipIf(!drawable)('a fall in the picture', () => {
  it.each([[0, 1], [2, 2], [3, 3], [5, 4], [7, 5]])('is never driven through: whole rides of somebody who looks for cars and stays down until the game puts him back (who %i, seed %i)', (who, seed) => {
    const stage = createStage(track), s = open({ who, seed, gear: who === 2 ? 2 : gearOf(who) }, stage), gear = who === 2 ? 2 as GearId : gearOf(who), drive = createRowdy(track, seed, true), falls: { cause: string; high: number; far: number; time: number }[] = [];
    let pictures = 0, body = 0, arms = 0, bad = 0, where = '', now: { cause: string; high: number; far: number; time: number; x: number; z: number; land: boolean } | null = null;
    for (let ms = FRAME; ms < 240_000 && s.finished === null; ms += FRAME) {
      const events = s.update(ms, drive(s, ms), []), r = s.rider, down = s.fallen('me');
      for (const e of events) if (e.type === 'crash') now = { cause: e.cause, high: 0, far: 0, time: 0, x: r.x, z: r.z, land: false };
      expect(down !== null).toBe(r.crash !== null); if (now && down) { now.time += FRAME / 1000; now.high = Math.max(now.high, down.fall.high); if (!now.land) now.far = Math.hypot(r.x - now.x, r.z - now.z); if (now.time > 0.25 && down.fall.high < 0.5) now.land = true; }
      if (now && !down) { falls.push(now); now = null; }
      stage.draw([{ id: 'me', who, gear, state: r, hero: true, body: down }], 1 / 60, s.cars); if (!down) continue;
      const b = boardOf(s, 'me')!; if (!s.cars.some(c => Math.hypot(c.x - r.x, c.z - r.z) < 5.5 || Math.hypot(c.x - b.x, c.z - b.z) < 4)) continue; const d = stage.inside('me', r, s.cars, gear === 1 ? undefined : b); pictures++; if (Math.max(d.body, d.arms) > SEEN) bad++;
      if (Math.max(d.body, d.arms) > Math.max(body, arms)) where = `at ${(ms / 1000).toFixed(2)} s, ${now?.cause}, ${now?.time.toFixed(2)} s after it`; body = Math.max(body, d.body); arms = Math.max(arms, d.arms);
    }
    const hit = falls.filter(f => f.cause === 'car'), mid = (l: number[]) => l.sort((a, b) => a - b)[l.length >> 1] ?? 0;
    console.log(`  ${characterOf(who).name}: ${falls.length} falls, ${hit.length} by a car, ${mid(hit.map(f => f.high)).toFixed(1)} m high and ${mid(hit.map(f => f.far)).toFixed(1)} m far in the middle, at most ${Math.max(...hit.map(f => f.high)).toFixed(1)} and ${Math.max(...hit.map(f => f.far)).toFixed(1)}, back after ${mid(falls.map(f => f.time)).toFixed(1)} s; ${pictures} pictures with a car near, ${bad} of them with more than ${SEEN * 100} cm inside, deepest ${(body * 100).toFixed(1)} cm, arms ${(arms * 100).toFixed(1)} cm ${where}`);
    expect(hit.length).toBeGreaterThan(who === 5 ? 0 : 2); expect(pictures).toBeGreaterThan(who === 5 ? 20 : 100); expect(bad / pictures).toBeLessThan(0.004); expect(Math.max(body, arms), where).toBeLessThan(0.09);
    for (const f of falls) { expect(f.high).toBeLessThan(LIMITS.high + 0.9); expect(f.far).toBeLessThan(LIMITS.far + 6); expect(f.time).toBeGreaterThan(T.respawnMin - 0.05); expect(f.time).toBeLessThan(T.respawnMax + 0.1); }
  });

  it('stays on the bridge, however far he leans over the parapet when he runs into it, and is never faster than he came', () => {
    // who, on what, how fast, how steeply, metres down the bridge, metres right of the middle
    const cases = [[2, 1, 28, 1.13, 97, -2.55], [4, 1, 26.8, -1.14, 35, 2.32], [2, 1, 14.8, 1.34, 105, -2.37], [2, 1, 25.2, 0.91, 121, -1.9], [4, 1, 15.4, -1.16, 74, 3.24], [4, 1, 18.7, -1.13, 124, 3.51], [1, 1, 24.8, 1.08, 94, -2.71], [0, 1, 25.4, -1.19, 111, 3.28],
      [4, 1, 27.8, 1.09, 13, -1.56], [0, 1, 26.1, 1.07, 47, -1.9], [5, 1, 14.8, 1.03, 26, -3.32], [2, 0, 13.2, 0.38, 13, -0.96], [2, 1, 25.2, -1.31, 76, 3.32], [4, 1, 21.7, -1.22, 78, 2.54], [5, 1, 9.5, 0.71, 72, -3.66], [6, 3, 17.6, -0.41, 63, 3.15], [0, 0, 11, -0.9, 60, 2], [3, 1, 20, 1.2, 60, -2]] as const;
    // the land of the tests is flat beside the bridge; here there is a valley
    const { s0, s1 } = track.data.bridge, q = { s: s0, d: 0 }, valley = { ...ground, height: (x: number, z: number) => { track.projectTo(x, z, q.s, q); return q.s > s0 && q.s < s1 && Math.abs(q.d) > track.halfWidth(q.s, q.d) + 1.36 ? track.surfaceY(q.s, 0) - 45 : ground.height(x, z); } }; let falls = 0, out = 0, fast = 0, note = '';
    for (const [who, gear, v, turn, s, d] of cases) for (const more of [0, 0.03]) {
      const stage = createStage(track), ride = createSession(track, valley, createHazards([]), { seed: 1, bots: 0, traffic: 0, gridIndex: 0, assist: 0, solo: true, who, gear, shapes, figure: stage.figure }); let ms = 0, fell = false; ride.update(ms += FRAME, still, []); ride.put(s0 + s, d, v, turn + more * Math.sign(turn));
      for (let i = 0; i < 60 * 4; i++) {
        const down = ride.fallen('me'); if (!fell) stage.draw([{ id: 'me', who, gear, state: ride.rider, hero: true, body: null }], 1 / 60, []); else if (!down) break; ride.update(ms += FRAME, still, []); const b = ride.fallen('me'); if (!b) continue; if (!fell) falls++; fell = true;
        const [x, , z] = b.fall.mid, at = track.project(x, z, ride.rider.s), over = Math.abs(at.d) - track.halfWidth(at.s, at.d) - 0.86; if (over > out) { out = over; note = `${characterOf(who).name} on ${gear} with ${v} m/s`; } fast = Math.max(fast, Math.hypot(...b.fall.vel) - v);
      }
    }
    console.log(`  ${falls} falls, the middle of him at most ${(out * 100).toFixed(0)} cm beyond the face of the parapet (${note || 'never'}), at most ${fast.toFixed(1)} m/s faster than he came`);
    expect(falls).toBeGreaterThan(30); expect(out, note).toBeLessThan(0.05); expect(fast, note).toBeLessThan(2);
  });

  /** Every vertex drawn of somebody, by what it belongs to. */
  const skinOf = (stage: Drawn, id: string) => { const out = new Map<string, number[]>(); stage.each(id, (x, y, z, _, part = 'skin') => { let l = out.get(part); if (!l) out.set(part, l = []); l.push(x, y, z); }); return out; };
  it('begins in the very pose of the picture before it, for everybody, on everything, with everything he wears', () => {
    const ways: [string, Parameters<typeof act>[0]][] = [['rolling', {}], ['tucked', { tuck: true }], ['arms spread', { brake: true }], ['across', { slide: true, steer: 0.6 }]]; let worst = 0, what = '', seen = 0;
    for (let who = 0; who < 8; who++) for (const gear of characterOf(who).gears) for (const [name, c] of ways) for (const armed of [false, true]) {
      if (armed && who > 5) continue; const stage = createStage(track), s = open({ who, gear, traffic: 0, ...(armed ? { mode: 1, bots: 2, rockets: true } : {}) }, stage), draw = () => { const r = s.rider; r.flags |= F.Lamp; stage.draw([{ id: 'me', who, gear, state: r, hero: true, body: s.fallen('me') }], 1 / 60, []); return skinOf(stage, 'me'); };
      let ms = 0; s.update(ms += FRAME, still, []); s.put(700, 1.5, 17); for (let i = 0; i < 40; i++) { s.update(ms += FRAME, act(c), []); draw(); } if (s.rider.crash) continue;
      const before = draw(), v = [s.rider.vx, s.rider.vy, s.rider.vz]; s.trip('pole'); s.update(ms += FRAME, still, []); const after = draw(); expect(s.rider.crash).not.toBeNull(); expect([...after.keys()].sort()).toEqual([...before.keys()].sort()); seen++;
      for (const [part, P] of after) { const Q = before.get(part)!; expect(P.length).toBe(Q.length); if (/wheel|rotor|drone|truck/.test(part)) continue; for (let i = 0; i < P.length; i += 3) { const d = Math.hypot(...[0, 1, 2].map(k => P[i + k] - Q[i + k] - v[k] / 60)); if (d > worst) { worst = d; what = `${part}, ${characterOf(who).name} on ${gear}, ${name}${armed ? ', armed' : ''}`; } } }
    }
    console.log(`  ${seen} falls; from one picture to the next nothing drawn is farther than ${(worst * 100).toFixed(1)} cm from where his speed takes it (${what})`); expect(seen).toBeGreaterThan(80); expect(worst, what).toBeLessThan(0.05);
  });
  it('what he wears on his back and his brow rests on the road and does not sink into it', () => {
    let deepest = 0, what = '', lies = 0; for (const who of [0, 1, 2, 3, 4, 5]) for (const [i, cause] of (['highside', 'rocket', 'bend', 'shove'] as const).entries()) {
      const gear = characterOf(who).gears[i % characterOf(who).gears.length], stage = createStage(track), s = open({ who, gear, traffic: 0, mode: 1, bots: 1, rockets: true, seed: who + 9 * i }, stage); let ms = 0; s.update(ms += FRAME, still, []); s.put(560 + 330 * i, 0.4, 14);
      const draw = () => { const r = s.rider; r.flags |= F.Lamp; stage.draw([{ id: 'me', who, gear, state: r, hero: true, body: s.fallen('me') }], 1 / 60, []); }; for (let n = 0; n < 30; n++) { s.update(ms += FRAME, still, []); draw(); } s.trip(cause);
      for (let n = 0; n < 60 * 5; n++) {
        s.update(ms += FRAME, still, []); if (!s.rider.crash) break; draw(); if (s.fallen('me')!.fall.still > 0.05) lies++;
        stage.each('me', (x, y, z, _, part) => { if (!part || !/launcher|headlamp|skate/.test(part)) return; const q = track.project(x, z, s.rider.s), over = Math.abs(q.d) - track.halfWidth(q.s, q.d); if (over > 2) return; const d = track.surfaceY(q.s, q.d) - y; if (d > deepest) { deepest = d; what = `${part}, ${characterOf(who).name}, ${cause}, ${(n / 60).toFixed(2)} s`; } });
      }
    }
    console.log(`  deepest ${(deepest * 100).toFixed(1)} cm in the road (${what}), ${lies} pictures of somebody who lies still`); expect(lies).toBeGreaterThan(60); expect(deepest, what).toBeLessThan(0.05);
  });

  /** One player looks for cars, another one rides a little behind him and sees him through a network that needs 50 to 90 ms. */
  it('another player falls here, too: never through a car, without a jerk, and about where he lies on his own screen', () => {
    let pictures = 0, bad = 0, body = 0, where = '', falls = 0, late = 0, jump = 0; const off: number[] = [];
    for (const [who, seed] of [[0, 1], [2, 4], [6, 3], [3, 6]]) {
      const gear = gearOf(who), stage = createStage(track), own = createStage(track), his = open({ who, seed, solo: false }, own), mine = open({ seed, solo: false, whoOf: () => who, gearOf: () => gear }, stage), drive = createRowdy(track, seed, true), play = createPlayback(), rnd = random(seed), out = newNetState();
      const mail: { at: number; s: RiderNetState }[] = [], you = (state: RiderNetState) => ({ id: 'you', name: 'you', bot: false, state, news: play.last }); let sent = -99, last = 0, was: { x: number; y: number; z: number; v: number } | null = null, end: { x: number; z: number } | null = null, gone = 0;
      for (let ms = FRAME; ms < 170_000 && his.finished === null; ms += FRAME) {
        his.update(ms, drive(his, ms), []); own.draw([{ id: 'me', who, gear, state: his.rider, hero: true, body: his.fallen('me') }], 1 / 60, his.cars); if (ms - sent >= 48) { sent = ms; last = Math.max(last, ms + 50 + 40 * rnd()); mail.push({ at: last, s: { ...his.rider } }); }
        while (mail.length && mail[0].at <= ms) play.push([mail.shift()!.s], ms);
        const st = play.sample(ms, out, 0); mine.put(Math.max(5, his.rider.s - 14), 2.7, 1); mine.update(ms, still, st ? [you(st)] : []); if (!st) continue;
        const d = mine.fallen('you'), down = (st.flags & F.Crashed) !== 0; expect(d !== null).toBe(down); const o = mine.beside(you(st), gear); if (down) gone++; else gone = 0; if (gone === 1) { falls++; if (his.rider.crash) late = Math.max(late, his.rider.crash.time); }
        // where he lay at the end on both screens
        if (d && his.rider.crash) end = { x: d.fall.mid[0] - his.fallen('me')!.fall.mid[0], z: d.fall.mid[2] - his.fallen('me')!.fall.mid[2] }; if (!d && end) { off.push(Math.hypot(end.x, end.z)); end = null; }
        if (d) { const [x, y, z] = d.fall.mid, v = Math.hypot(...d.fall.vel); if (was) jump = Math.max(jump, Math.hypot(x - was.x, y - was.y, z - was.z) - Math.max(v, was.v) / 60); was = { x, y, z, v }; } else was = null;
        stage.draw([{ id: 'you', who, gear, state: o, body: d }], 1 / 60, mine.cars); if (!d) continue; const b = gear === 1 ? undefined : boardOf(mine, 'you')!; if (!mine.cars.some(c => Math.hypot(c.x - o.x, c.z - o.z) < 5.5 || (b && Math.hypot(c.x - b.x, c.z - b.z) < 4))) continue;
        const deep = stage.inside('you', o, mine.cars, b), most = Math.max(deep.body, deep.arms); pictures++; if (most > SEEN) bad++; if (most > body) { body = most; where = `who ${who} at ${(ms / 1000).toFixed(2)} s, ${gone} pictures after his fall began`; }
      }
    }
    off.sort((a, b) => a - b); console.log(`  ${falls} falls seen ${(late * 1000).toFixed(0)} ms late at most, ${(jump * 100).toFixed(3)} cm of a jerk, ${pictures} pictures with a car near, ${bad} with more than ${SEEN * 100} cm inside, deepest ${(body * 100).toFixed(1)} cm ${where}; at the end ${off[off.length >> 1].toFixed(2)} m from the truth in the middle, ${off[Math.floor(off.length * 0.9)].toFixed(2)} m for nine of ten, at most ${off.at(-1)!.toFixed(2)} m; at most ${(jump * 100).toFixed(1)} cm farther in one picture than his speed`);
    expect(falls).toBeGreaterThan(12); expect(late).toBeLessThan(0.35); expect(pictures).toBeGreaterThan(300); expect(bad / pictures).toBeLessThan(0.01); expect(body, where).toBeLessThan(0.12); expect(off[off.length >> 1]).toBeLessThan(1.2); expect(jump).toBeLessThan(0.12);
  });
  it('an alien whose board blows up flies off it, lies there for a moment among the cars and is gone', () => {
    let pictures = 0, most = 0, falls = 0, high = 0; const stage = createStage(track);
    for (let seed = 1; seed < 9; seed++) {
      const s = open({ mode: 1, bots: 7, seed, solo: false }, stage), all: GameEvent[] = []; let ms = 0; const seen = new Set<string>(), ended = new Map<string, number>();
      // each of them takes its last hit when a car is a little ahead of it
      const out = new Set<number>(), knocks: { bot: number; t: number; hits: number }[] = [];
      while (ms < 90_000) {
        s.put(Math.max(5, Math.min(...s.bots.map(b => b.state.s)) - 8), 2.6, 1); all.push(...s.update(ms += FRAME, still, []).filter(e => e.type === 'thud' || e.type === 'blast' || e.type === 'rasp').map(e => ({ ...e })));
        if (ms > 14_000) s.bots.forEach((b, i) => { if (!out.has(i) && s.cars.some(c => c.s - b.state.s > 6 && c.s - b.state.s < 9)) { out.add(i); knocks.push({ bot: i, t: Math.round(ms) + 20, hits: 3 }); s.setKnocks([...knocks]); } });
        const people = s.bots.filter(b => !(b.state.flags & F.Gone)).map(b => ({ id: b.id, who: b.who, gear: b.gear, state: b.state, body: s.fallen(b.id) })); if (!people.length) break; stage.draw(people, 1 / 60, s.cars);
        for (const b of s.bots) { const d = s.fallen(b.id); if (!d) { if (seen.has(b.id) && !ended.has(b.id)) { ended.set(b.id, ms); expect(b.state.flags & F.Gone).toBeTruthy(); } continue; } if (!seen.has(b.id)) { seen.add(b.id); falls++; } high = Math.max(high, d.fall.high); expect(b.state.flags & F.Gone).toBeFalsy();
          const p = boardOf(s, b.id)!; if (!s.cars.some(c => Math.hypot(c.x - b.state.x, c.z - b.state.z) < 5.5 || Math.hypot(c.x - p.x, c.z - p.z) < 4)) continue; const q = stage.inside(b.id, b.state, s.cars, p); pictures++; most = Math.max(most, q.body, q.arms); }
      }
      expect(seen.size).toBe(out.size); if (seen.size) { expect(all.some(e => e.type === 'thud' && seen.has(e.id))).toBe(true); expect(all.filter(e => e.type === 'blast' && e.kind === 'board').length).toBe(seen.size); }
    }
    console.log(`  ${falls} of them, at most ${high.toFixed(1)} m high, ${pictures} pictures with a car near, deepest ${(most * 100).toFixed(1)} cm`); expect(falls).toBeGreaterThan(10); expect(pictures).toBeGreaterThan(100); expect(most).toBeLessThan(0.09); expect(high).toBeGreaterThan(1.8); expect(high).toBeLessThan(6);
  });
});

describe.skipIf(!drawable)('the camera sees a fall', () => {
  it('from outside of every car, with all of him in the picture, and turns after him without a jerk', () => {
    const CALM = { fovScale: 1, shake: 0, reduced: true }, AROUND = [[0, 0, 0], [0.15, 0, 0], [-0.15, 0, 0], [0, 0.15, 0], [0, -0.15, 0], [0, 0, 0.15], [0, 0, -0.15]]; let falls = 0, views = 0, near = 0, hidden = 0, cut = 0, early = 0, swing = 0, dash = 0, where = '', inside = '';
    for (const [who, seed] of [[0, 1], [2, 2], [3, 3], [7, 5], [1, 7], [4, 8]]) {
      const s = open({ who, seed }), drive = createRowdy(track, seed, true), cam = createChaseCamera(track, ground, things, s.traffic); let was: { yaw: number; pitch: number; x: number; y: number; z: number } | null = null, age = 0, balls: Float64Array | undefined;
      for (let ms = FRAME; ms < 170_000 && s.finished === null; ms += FRAME) {
        s.update(ms, drive(s, ms), []); const r = s.rider, p = cam.update(1 / 60, r, CALM), d = s.fallen('me'); if (!d || !r.crash) { was = null; age = 0; continue; } if (!age++) falls++; views++;
        const l = Math.hypot(p.tx - p.x, p.ty - p.y, p.tz - p.z), f = [(p.tx - p.x) / l, (p.ty - p.y) / l, (p.tz - p.z) / l], h = Math.hypot(f[0], f[2]), side = [-f[2] / h, 0, f[0] / h], up = [side[1] * f[2] - side[2] * f[1], side[2] * f[0] - side[0] * f[2], side[0] * f[1] - side[1] * f[0]], tall = Math.tan(p.fov / 2);
        balls = d.fall.body.balls(balls); let out = false; const n = d.fall.body.plan.balls.length;
        for (let b = 0; b < n; b++) { const x = balls[b * 4] - p.x, y = balls[b * 4 + 1] - p.y, z = balls[b * 4 + 2] - p.z, a = x * f[0] + y * f[1] + z * f[2], u = (x * up[0] + y * up[1] + z * up[2]) / a / tall, v = (x * side[0] + z * side[2]) / a / tall / (16 / 9); if (a < 0.4 || Math.abs(u) > 1 || Math.abs(v) > 1) out = true; }
        if (out) { cut++; if (age <= 6) early++; where ||= `who ${who} at ${(ms / 1000).toFixed(2)} s, ${(age / 60).toFixed(2)} s after ${r.crash.cause}`; }
        const cars = s.cars.filter(c => Math.hypot(c.x - p.x, c.z - p.z) < 9); if (cars.length) { near++; if (cars.some(c => AROUND.some(([x, y, z]) => deepIn(c, p.x + x, p.y + y, p.z + z) > 0))) inside ||= `who ${who} at ${(ms / 1000).toFixed(2)} s`; const [x, y, z] = d.fall.mid; for (let k = 1; k < 15; k++) if (cars.some(c => deepIn(c, p.x + (x - p.x) * k / 16, p.y + (y - p.y) * k / 16, p.z + (z - p.z) * k / 16) > 0)) { hidden++; break; } }
        const yaw = Math.atan2(f[0], f[2]), pitch = Math.asin(f[1]); if (was && age > 2) { swing = Math.max(swing, Math.abs(Math.atan2(Math.sin(yaw - was.yaw), Math.cos(yaw - was.yaw))) * h, Math.abs(pitch - was.pitch)); dash = Math.max(dash, Math.hypot(p.x - was.x, p.y - was.y, p.z - was.z)); } was = { yaw, pitch, x: p.x, y: p.y, z: p.z };
      }
    }
    console.log(`  ${falls} falls, ${views} pictures, ${near} with a car near the lens; inside a car: ${inside || 'never'}; a car between lens and rider in ${hidden}; something of him outside of the picture in ${cut}, ${early} of them in the first tenth of a second (first ${where || 'never'}); turns at most ${(swing * 57.3).toFixed(1)} degrees and goes at most ${dash.toFixed(2)} m from one picture to the next`);
    expect(falls).toBeGreaterThan(30); expect(near).toBeGreaterThan(300); expect(inside).toBe(''); expect(hidden / near).toBeLessThan(0.08); expect(cut / views).toBeLessThan(0.04); expect(swing * 57.3).toBeLessThan(7); expect(dash).toBeLessThan(0.75);
  });
  it('passes the car that has hit him on the side to which he flies, so that not even a van gets between them', () => {
    const o = { fovScale: 1, shake: 0.5, reduced: false }, c = newCar(), covered: string[] = []; let hits = 0, views = 0;
    for (let k = 0; hits < 16 && k < 60; k++) {
      const s = open({ who: k % 6, seed: 1 + k * 7, traffic: 1 }), cam = createChaseCamera(track, ground, things, s.traffic), from = 20_000 + 7000 * (k % 9), off = ((k * 5) % 9 - 4) * 0.19; let at = 0, van = -1; if (!real) return;
      for (let ms = from; ms < from + 40_000 && van < 0; ms += 250) for (let i = 0; i < s.traffic.count; i++) { const q = s.traffic.where(i, ms); if (q > 300 && q < 4000 && s.traffic.pose(i, ms, c) && c.kind === 'van' && Math.abs(track.at(q).kappa) < 0.012) { van = i; at = ms; break; } } if (van < 0) continue;
      const v = 8 + (k * 7) % 21, lane = c.d + off; let ms = at - 1000; s.update(ms, still, []); s.put(c.s - 2.8 - v, lane, v);
      for (let i = 0; i < 90 && !s.rider.crash; i++) { ms += FRAME; const r = s.rider, p = track.at(r.s + 6 + r.speed * 0.45), h = Math.hypot(p.tx, p.tz), a = Math.atan2(p.x - p.tz / h * lane - r.x, p.z + p.tx / h * lane - r.z) - r.yaw; s.update(ms, act({ steer: Math.max(-1, Math.min(1, -3.2 * Math.atan2(Math.sin(a), Math.cos(a)))) }), []); cam.update(1 / 60, s.rider, o); }
      if (s.rider.crash?.cause !== 'car') continue; hits++; let gone = 0, slow = 0.28;
      while (s.rider.crash) {
        slow += (1 - slow) * (1 - Math.exp(-1 / 60 / (slow < 0.5 ? 0.75 : 0.35))); ms += FRAME * slow; s.update(ms, still, []); const d = s.fallen('me'); if (!d) break; const p = cam.update(slow / 60, s.rider, o), X = d.fall.body.X; views++;
        if ([0, 1, 2, 9, 12].filter(b => Array.from({ length: 18 }, (_, i) => (i + 2) / 21).some(f => s.cars.some(q => deepIn(q, p.x + (X[b * 3] - p.x) * f, p.y + (X[b * 3 + 1] - p.y) * f, p.z + (X[b * 3 + 2] - p.z) * f) > 0))).length > 3) gone++;
      } if (gone > 4) covered.push(`#${k} at ${v} m/s, ${off.toFixed(2)} m beside: ${gone} pictures`);
    }
    console.log(`  ${hits} hits by vans, ${views} pictures; hidden behind one for more than four of them in ${covered.length}: ${covered.join(', ')}`); expect(hits).toBeGreaterThan(9); expect(covered.length).toBe(0);
  });
});

describe.skipIf(!drawable)('whoever lies on the road', () => {
  it('is no road for rivals: they ride round him in time, on the side that is free, and smoothly', () => {
    let passed = 0, through = 0, deepest = 0, fast = 0, sharp = 0, note = ''; const idle = { steer: 0, tuck: false, brake: false, slide: false }; let B: Float64Array | undefined;
    for (const mode of [0, 1] as const) for (const seed of [1, 2, 3, 4]) {
      const s = open({ seed, mode, bots: 7, solo: false, skills: false }), was = new Map<string, number[]>(); let ms = 0; const go = (): void => { ms += FRAME; s.update(ms, idle, []); };
      for (const at of [24_000, 40_000, 55_000, 71_000, 86_000, 101_000]) {
        // on the line of one of them, some metres before him, and slower than he is
        while (ms < at) go(); const row = s.bots.map(b => b.state).sort((a, b) => b.s - a.s), him = row[(seed + at / 1000) % 4], line = track.project(him.x, him.z, him.s).d; s.put(him.s + 7 + 4 * (seed % 4), line + 0.4 * (seed % 3 - 1), Math.max(6, Math.hypot(him.vx, him.vz)) * 0.8); s.trip(seed % 2 ? 'shove' : 'highside'); was.clear(); const done = new Set<string>(), hit = new Set<string>();
        for (let i = 0; i < 60 * 3.6 && s.fallen('me'); i++) {
          go(); const d = s.fallen('me'); if (!d) break; B = d.fall.body.balls(B); const n = d.fall.body.plan.balls.length, [x, , z] = d.fall.mid;
          for (const b of s.bots) {
            // how fast he goes aside and how hard he turns into it, over a tenth of a second: from one picture to the next there is more rounding than movement
            const o = b.state, q = { ...track.project(o.x, o.z, o.s) }, l = was.get(b.id) ?? []; was.set(b.id, l); l.push(q.d); if (l.length > 12) { const [a, m, e] = [l.at(-13)!, l.at(-7)!, q.d]; fast = Math.max(fast, Math.abs(e - m) * 10); sharp = Math.max(sharp, Math.abs(e - 2 * m + a) * 100); }
            if (Math.abs(q.s - track.project(x, z, q.s).s) < 1.5 && !done.has(b.id)) { done.add(b.id); passed++; } if (Math.hypot(o.x - x, o.z - z) > 2.5) continue;
            let deep = 0; for (let j = 0; j < n; j++) { const y = B[j * 4 + 1] - o.y; if (y < 1.6 && y > -0.4) deep = Math.max(deep, 0.25 + B[j * 4 + 3] - Math.hypot(B[j * 4] - o.x, B[j * 4 + 2] - o.z)); }
            if (deep > 0.03 && !hit.has(b.id)) { hit.add(b.id); through++; note ||= `mode ${mode} seed ${seed} ${b.id} at ${(ms / 1000).toFixed(2)} s`; } deepest = Math.max(deepest, deep);
          }
        }
        while (s.rider.crash) go();
      }
    }
    console.log(`  rivals passed somebody who lay there ${passed} times, ${through} of them touched him (${note}), deepest ${(deepest * 100).toFixed(0)} cm; aside at most at ${fast.toFixed(1)} m/s, turning into it with ${sharp.toFixed(0)} m/s2 at most`);
    expect(passed).toBeGreaterThan(40); expect(through / passed).toBeLessThan(0.06); expect(deepest).toBeLessThan(0.45); expect(fast).toBeLessThan(4.2); expect(sharp).toBeLessThan(20);
  });
  it('trips up whoever rides over him, but throws nobody down, and gets a kick', () => {
    for (const [v, off] of [[8, 0], [15, 0.15], [24, -0.1]]) {
      const s = open({ traffic: 0, solo: false }), at = track.at(1500), l = Math.hypot(at.tx, at.tz), st = Object.assign(newNetState(), { x: at.x - at.tz / l * 1.6, y: track.surfaceY(1500, 1.6), z: at.z + at.tx / l * 1.6, s: 1500, yaw: Math.atan2(at.tx, at.tz), flags: F.Crashed }), you = [{ id: 'you', name: 'you', bot: false, state: st }]; let ms = 0;
      const events: string[] = [], go = (): void => { ms += FRAME; st.t = ms; for (const e of s.update(ms, { steer: 0, tuck: false, brake: false, slide: false }, you)) events.push(e.type); }; for (let i = 0; i < 90; i++) go(); s.put(1500 - v * 0.6 - 1, 1.6 + off, v); for (let i = 0; i < 30; i++) go();
      expect(s.fallen('you')).not.toBeNull(); const lay = [...s.fallen('you')!.fall.mid]; events.length = 0; let moved = 0, slow = 99; for (let i = 0; i < 40; i++) { go(); const m = s.fallen('you')!.fall.mid; moved = Math.max(moved, Math.hypot(m[0] - lay[0], m[2] - lay[2])); slow = Math.min(slow, s.rider.speed); }
      expect(events.filter(e => e === 'bump').length, `${v} m/s`).toBeGreaterThan(0); expect(events, `${v} m/s`).not.toContain('crash'); expect(s.rider.crash).toBeNull(); expect(s.rider.s).toBeGreaterThan(1502); expect(slow).toBeLessThan(v * 0.985); expect(moved, `${v} m/s`).toBeGreaterThan(0.03);
    }
  });
});
