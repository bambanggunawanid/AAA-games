/** Falls in the game itself, judged by what is really drawn (steel.ts): nobody who lies there or flies is ever inside a car, on his own screen or on that of others, and a fall begins in the pose of the picture before. */
import { beforeAll, describe, expect, it, vi } from 'vitest';
import { RiderFlags as F, type RiderNetState } from '../../src/net/types.ts';
import type { CarView, GameEvent, SessionOptions } from '../../src/game/types.ts';
import { newNetState } from '../../src/game/bots.ts';
import { createChaseCamera } from '../../src/game/camera.ts';
import { LIMITS } from '../../src/game/fall.ts';
import { blowOf, createFalls } from '../../src/game/fallen.ts';
import { exactly, reshape } from '../../src/game/manners.ts';
import { random } from '../../src/game/math.ts';
import { createHazards } from '../../src/game/obstacles.ts';
import { characterOf, type GearId } from '../../src/game/roster.ts';
import { createSession, type SessionPlus } from '../../src/game/session.ts';
import type { Shapes } from '../../src/game/shapes.ts';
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
    expect(hit.length).toBeGreaterThan(who === 5 ? 0 : 4); expect(pictures).toBeGreaterThan(who === 5 ? 20 : 100); expect(bad / pictures).toBeLessThan(0.004); expect(Math.max(body, arms), where).toBeLessThan(0.09);
    for (const f of falls) { expect(f.high).toBeLessThan(LIMITS.high + 0.9); expect(f.far).toBeLessThan(LIMITS.far + 6); expect(f.time).toBeGreaterThan(T.respawnMin - 0.05); expect(f.time).toBeLessThan(T.respawnMax + 0.1); }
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
    off.sort((a, b) => a - b); console.log(`  ${falls} falls seen ${(late * 1000).toFixed(0)} ms late at most, ${pictures} pictures with a car near, ${bad} with more than ${SEEN * 100} cm inside, deepest ${(body * 100).toFixed(1)} cm ${where}; at the end ${off[off.length >> 1].toFixed(2)} m from the truth in the middle, ${off[Math.floor(off.length * 0.9)].toFixed(2)} m for nine of ten, at most ${off.at(-1)!.toFixed(2)} m; at most ${(jump * 100).toFixed(1)} cm farther in one picture than his speed`);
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
