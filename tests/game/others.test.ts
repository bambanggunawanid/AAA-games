/** Other players who fall (src/game/others.ts), when the network is not kind: news that stop in mid-air, a silence in which he got up and fell again, and somebody who only looks on. */
import { beforeAll, describe, expect, it, vi } from 'vitest';
import { RiderFlags as F, type RiderNetState } from '../../src/net/types.ts';
import { createPlayback } from '../../src/net/playback.ts';
import { newNetState } from '../../src/game/bots.ts';
import { exactly, reshape } from '../../src/game/manners.ts';
import { random } from '../../src/game/math.ts';
import { createHazards } from '../../src/game/obstacles.ts';
import { createWatch } from '../../src/game/others.ts';
import { createSession, type SessionPlus } from '../../src/game/session.ts';
import type { Shapes } from '../../src/game/shapes.ts';
import { newCar } from '../../src/game/traffic.ts';
import type { OtherRider, SessionOptions } from '../../src/game/types.ts';
import { act, still } from './plain.ts';
import { carShapes, createStage, drawable, load } from './steel.ts';
import { made, madeGround, real, realGround } from './world.ts';

vi.setConfig({ testTimeout: 120_000, hookTimeout: 60_000 });

const FRAME = 1000 / 60, track = real ?? made, ground = realGround ?? madeGround, things = createHazards([]);
let shapes: Shapes; beforeAll(async () => { shapes = await carShapes(); reshape(exactly(shapes)); if (drawable) await load(); });
const open = (o: Partial<SessionOptions>): SessionPlus => createSession(track, ground, things, { seed: 1, bots: 0, traffic: 2, gridIndex: 0, assist: 0.5, solo: false, skills: true, shapes, ...o });

/** Puts somebody `ahead` ms before a car on its line, once the race runs. Returns the race clock, or 0 when none is good for it. */
function before(s: SessionPlus, from: number, speed: number, ahead = 700): number {
  const c = newCar(); for (let ms = from; ms < from + 40_000; ms += 500) for (let i = 0; i < s.traffic.count; i++) {
    const at = s.traffic.where(i, ms + ahead); if (at < 250 || at > track.length - 400 || !s.traffic.pose(i, ms + ahead, c)) continue; s.update(ms, still, []); s.put(at - 2.7 - speed * ahead / 1000, c.d, speed); return ms;
  } return 0;
}
/** What one player tells reaches the others after 50 to 80 ms, or never. */
function wire(seed: number) {
  const play = createPlayback(), rnd = random(seed), mail: { at: number; s: RiderNetState }[] = [], out = newNetState(); let sent = -99, last = 0;
  return (ms: number, state: RiderNetState, lost = false): OtherRider | null => {
    if (ms - sent >= 48 && !lost) { sent = ms; last = Math.max(last, ms + 50 + 30 * rnd()); mail.push({ at: last, s: { ...state } }); } while (mail.length && mail[0].at <= ms) play.push([mail.shift()!.s], ms);
    const st = play.sample(ms, out, 0); return st && { id: 'you', name: 'you', bot: false, state: st, news: play.last };
  };
}

describe('another player who is down', () => {
  it('falls on by himself when his news stop in mid-air, instead of hanging there, and is where he says when they come again', () => {
    let falls = 0, up = 0, hang = 0; const off: number[] = [];
    for (const [n, gap] of [400, 900, 1500, 2500, 1e9, 700, 1200, 1e9].entries()) {
      const speed = 13 + n * 1.7, his = open({ seed: 30 + n }), mine = open({ seed: 30 + n }), post = wire(n); let ms = before(his, 16_000, speed), hit = 0, hung = 0; if (!ms) continue; mine.update(ms, still, []);
      for (let i = 0; i < 60 * 5; i++) {
        his.update(ms += FRAME, still, []); if (his.rider.crash && !hit) hit = ms; const you = post(ms, his.rider, hit > 0 && ms > hit + 180 + 40 * n && ms < hit + 180 + 40 * n + gap); mine.put(Math.max(5, his.rider.s - 12), 2.7, 1); mine.update(ms, still, you ? [you] : []);
        const d = mine.fallen('you'); if (hit && !his.rider.crash) break; if (!d) continue; if (!hung && !up) falls++; const v = Math.hypot(...d.fall.vel); if (d.fall.high > 1.3) up++;
        // at the top of his flight he is slow for a moment, but not for longer
        hung = d.fall.high > 1.2 && v < 2.5 ? hung + FRAME : 0; hang = Math.max(hang, hung); const h = his.fallen('me'); if (h && h.fall.still > 0.2 && gap < 2000) { off.push(Math.hypot(h.fall.mid[0] - d.fall.mid[0], h.fall.mid[2] - d.fall.mid[2])); break; }
      }
    }
    expect(up).toBeGreaterThan(150); expect(falls).toBeGreaterThan(0); expect(hang).toBeLessThan(330); expect(off.length).toBeGreaterThan(3); expect(Math.max(...off)).toBeLessThan(5);
  });
  it('falls anew where he is said to be, when he has got up and fallen again in a silence; nobody is dragged down the road', () => {
    const s = open({ traffic: 0 }), l = (at: number) => { const r = track.at(at); return Math.hypot(r.tx, r.tz); }, on = (at: number, v: number, t: number): RiderNetState => { const r = track.at(at), k = 1 / l(at); return Object.assign(newNetState(), { t, x: r.x - r.tz * k * 1.5, y: track.surfaceY(at, 1.5), z: r.z + r.tx * k * 1.5, s: at, yaw: Math.atan2(r.tx, r.tz), vx: r.tx * v, vy: r.ty * v, vz: r.tz * v, flags: F.Crashed }); };
    let ms = 10_000, news = on(900, 0, ms); s.update(ms, still, []); s.put(880, 1.5, 0); const go = (): void => { ms += FRAME; s.update(ms, act({ brake: true }), [{ id: 'you', name: 'you', bot: false, state: { ...news, t: ms }, news }]); };
    for (let i = 0; i < 90; i++) { if (i % 3 === 0) news = on(900, 0, ms); go(); } const first = s.fallen('you')!; expect(first).not.toBeNull(); for (let i = 0; i < 100; i++) go(); expect(s.fallen('you')).toBe(first);
    // forty metres on, and sliding
    let where = 940, v = 9, fast = 0; for (let i = 0; i < 70; i++) { v = Math.max(0, v - 0.12); where += v / 60; if (i % 3 === 0) news = on(where, v, ms); const was = [...first.fall.mid]; go(); fast = Math.max(fast, Math.hypot(...s.fallen('you')!.fall.vel)); if (s.fallen('you') === first) expect(Math.hypot(first.fall.mid[0] - was[0], first.fall.mid[2] - was[2])).toBeLessThan(0.2); }
    const d = s.fallen('you')!, q = on(where, 0, 0); expect(d).not.toBe(first); expect(d.since).toBeGreaterThan(first.since); expect(fast).toBeLessThan(13); expect(Math.hypot(d.fall.mid[0] - q.x, d.fall.mid[2] - q.z)).toBeLessThan(1.5);
  });
});

describe.skipIf(!drawable)('somebody who only looks on', () => {
  it('sees riders thrown by the cars they hit, and neither stretched out in the air nor sunk into the road', () => {
    let falls = 0, pics = 0, flat = 0, sunk = 0, deep = 0, near = 0, thuds = 0;
    for (const [n, speed] of [12, 16, 20, 25].entries()) {
      const his = open({ seed: 50 + n }), stage = createStage(track), race = createWatch(track, ground, things, { seed: 50 + n, traffic: 2, shapes, figure: stage.figure, whoOf: () => 0, gearOf: () => 0 }), post = wire(n); let ms = before(his, 16_000, speed), was = false; expect(ms).toBeGreaterThan(0);
      for (let i = 0; i < 60 * 5; i++) {
        his.update(ms += FRAME, still, []); const p = post(ms, his.rider); if (!p) continue; thuds += race.update(ms, [p]).filter(e => e.type === 'thud').length; const body = race.fallen('you'), state = race.drawn(p, 0); stage.draw([{ id: 'you', who: 0, gear: 0, state, body }], 1 / 60, race.cars);
        expect(body !== null).toBe((p.state.flags & F.Crashed) !== 0); if (body && !was) { falls++; near += race.cars.some(c => Math.hypot(c.x - state.x, c.z - state.z) < 8) ? 1 : 0; } was = body !== null; if (!body) continue; const at = track.project(state.x, state.z, state.s); if (Math.abs(at.d) > 4) continue;
        let lo = 1e9, hi = -1e9, sink = 0, k = 0; stage.each('you', (x, y, z, _arm, part) => { if (part || k++ % 5) return; lo = Math.min(lo, y); hi = Math.max(hi, y); const q = track.project(x, z, state.s); if (Math.abs(q.d) < 4) sink = Math.max(sink, track.surfaceY(q.s, q.d) - y); });
        pics++; if (lo - track.surfaceY(at.s, at.d) > 0.4 && hi - lo < 0.6) flat++; if (sink > 0.12) sunk++; deep = Math.max(deep, sink);
      }
    }
    console.log(`  ${falls} falls, ${pics} pictures: ${flat} of somebody stretched out in the air, ${sunk} of somebody more than 12 cm in the road, at most ${(deep * 100).toFixed(1)} cm; ${thuds} blows heard`);
    expect(falls).toBe(4); expect(near).toBe(4); expect(pics).toBeGreaterThan(200); expect(flat / pics).toBeLessThan(0.05); expect(sunk).toBe(0); expect(thuds).toBeGreaterThan(8);
  });
});
