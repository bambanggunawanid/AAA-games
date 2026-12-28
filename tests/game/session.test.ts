import { describe, expect, it, vi } from 'vitest';
import { RiderFlags, type RiderNetState } from '../../src/net/types.ts';
import type { Controls, GameEvent, OtherRider, SessionOptions } from '../../src/game/types.ts';
import { createBots, newNetState } from '../../src/game/bots.ts';
import { random } from '../../src/game/math.ts';
import { createSession, type SessionPlus } from '../../src/game/session.ts';
import { createTrack } from '../../src/game/track.ts';
import { CAR, createTraffic } from '../../src/game/traffic.ts';
import { createDriver, DECENT, EXPERT } from './drivers.ts';
import { act, plainData, still } from './plain.ts';
import { syntheticGround } from './synthetic.ts';
import { made, madeGround, worlds } from './world.ts';

vi.setConfig({ testTimeout: 90_000 });                         // whole races, on a machine that may be busy

const plain = createTrack(plainData({ grade: 0.07 })), plainGround = syntheticGround(plain);
const base: SessionOptions = { seed: 11, bots: 0, traffic: 0, gridIndex: 0, assist: 0.5, solo: false };
const open = (o: Partial<SessionOptions> = {}, track = made, ground = madeGround) => createSession(track, ground, [], { ...base, ...o });
/** Updates at 60 per second from `from` to `to` (ms). */
function ride(s: SessionPlus, from: number, to: number, c: (ms: number) => Controls = () => still, others: OtherRider[] = [], each?: (ms: number) => void): GameEvent[] {
  const all: GameEvent[] = []; for (let i = Math.round(from * 0.06) + 1; i / 0.06 <= to + 1e-6; i++) { const ms = i / 0.06; each?.(ms); all.push(...s.update(ms, c(ms), others).map(e => ({ ...e }))); } return all;
}
const person = (id: string, track = plain): OtherRider & { put(s: number, d: number, v: number): void } => {
  const state: RiderNetState = newNetState();
  return { id, name: id, bot: false, state, put(s, d, v) { const p = track.at(s), l = 1 / Math.hypot(p.tx, p.tz); Object.assign(state, { x: p.x - p.tz * l * d, y: track.surfaceY(s, d), z: p.z + p.tx * l * d, vx: p.tx * v, vy: p.ty * v, vz: p.tz * v, yaw: Math.atan2(p.tx, p.tz), s }); } };
};

describe('determinism', () => {
  const rnd = random(8), plan = Array.from({ length: 900 }, () => act({ steer: rnd() < 0.5 ? 0 : (rnd() - 0.5) * 0.8, tuck: rnd() < 0.5, slide: rnd() < 0.12, brake: rnd() < 0.05 }));
  const play = (frames: (k: number) => number[], o: Partial<SessionOptions> = {}) => {
    const s = open({ bots: 3, traffic: 2, ...o }), log: number[] = []; s.update(0, still, []);
    for (let k = 0; k < plan.length; k++) { for (const f of frames(k)) s.update((k + f) * 100, plan[k], []); const r = s.rider; log.push(r.x, r.y, r.z, r.speed, r.yaw, r.lean, r.board, r.score, r.s, r.bump, ...s.bots.map(b => b.state.x), ...s.cars.map(c => c.s)); }
    return log;
  };
  it('gives the same ride at 20, 30, 60, 120 and 240 frames a second and with a stuttering clock', () => {
    const at = (n: number) => () => Array.from({ length: n }, (_, i) => (i + 1) / n), reference = play(at(6)), jitter = random(5);
    for (const n of [2, 3, 12, 24]) expect(play(at(n))).toEqual(reference);
    expect(play(() => { const f = [jitter(), jitter(), jitter()].sort(); return [...f, 1]; })).toEqual(reference);
  });
  it('gives the same rivals and cars to every client, also to one who joins late', () => {
    const a = open({ bots: 5, traffic: 2 }), b = open({ bots: 5, traffic: 2, gridIndex: 3, lateMs: 60_000 }); ride(a, 0, 62_000); b.update(61_983, still, []); b.update(62_000, still, []); a.update(62_000, still, []);
    expect(b.bots.map(p => p.state)).toEqual(a.bots.map(p => p.state)); expect(b.cars).toEqual(a.cars); expect(a.cars.length).toBeGreaterThan(5);
    expect(open({ bots: 5, seed: 12 }).bots.map(p => p.name)).not.toEqual(a.bots.map(p => p.name));
  });
});

describe('a race from start to finish', () => {
  it('stands on the grid until zero, in rows of two four metres apart, then pushes off', () => {
    const s = open(); s.update(-2000, still, []); const g = [0, 1, 2, 3].map(gridIndex => { const q = open({ gridIndex }); q.update(-10, still, []); return q.rider; });
    expect(g[0].d).toBeGreaterThan(1); expect(g[1].d).toBeLessThan(0); expect(g[0].s - g[2].s).toBeCloseTo(4, 5); expect(g[0].s).toBeLessThan(made.start);
    const x = s.rider.x; ride(s, -2000, -20, () => act({ tuck: true })); expect(s.rider.x).toBe(x); expect(s.rider.speed).toBe(0);
    const e = ride(s, -20, 3000); expect(e.filter(p => p.type === 'push').length).toBe(3); expect(s.rider.speed).toBeGreaterThan(3); expect(s.rider.d).toBeCloseTo(g[0].d, 0);
  });
  it('stops the clock on the line whatever the frame rate, then parks by itself', () => {
    const times: number[] = [];
    for (const fps of [30, 60, 144]) {
      const s = open(), drive = createDriver(made, EXPERT); let e: GameEvent | undefined;
      // the driver decides at a fixed rate, so only the frames differ
      let c = still, next = 0; const step = 1000 / fps;
      for (let ms = 0; s.finished === null && ms < 400_000; ms += step) { while (next <= ms) { c = { ...drive(s, next) }; next += 1000 / 30; } e = s.update(ms, c, []).find(p => p.type === 'finish') ?? e; }
      expect(e?.type).toBe('finish'); times.push(s.finished!);
      if (fps !== 60) continue;
      const t = s.clock; let calm = true; for (let ms = t; ms < t + 40_000; ms += step) { s.update(ms, act({ tuck: true, steer: 1 }), []); calm &&= s.rider.crash === null && Math.abs(s.rider.d) < 4; }
      expect(calm).toBe(true); expect(s.rider.speed).toBeLessThan(0.3); expect(s.rider.s).toBeLessThan(made.length - 5); expect(s.rider.s).toBeGreaterThan(made.finish + 20); expect(s.rider.flags & RiderFlags.Finished).toBeTruthy(); expect(s.finished).toBe(times[1]);
    }
    expect(Math.max(...times) - Math.min(...times)).toBeLessThan(900);
  });
  it('crashes with words, comes back on request, and starts over with restart', () => {
    const s = open({}, plain, plainGround), all = ride(s, 0, 20_000, ms => act({ steer: ms > 9000 ? 1 : 0 }), [], () => { if (s.rider.crash) s.respawn(); });
    const crash = all.find(e => e.type === 'crash'); expect(crash).toBeDefined(); if (crash?.type === 'crash') { expect(crash.title.length).toBeGreaterThan(5); expect(crash.hint.length).toBeGreaterThan(5); }
    expect(all.some(e => e.type === 'reset')).toBe(true); s.respawn(true); expect(s.rider.speed).toBe(0); expect(s.rider.score).toBe(0); expect(s.rider.s).toBeLessThan(plain.start); expect(s.finished).toBeNull();
    ride(s, -1000, 4000); expect(s.rider.speed).toBeGreaterThan(3);
  });
  it('forgets the last run on a restart: asking for the road again right away does not jump down the course', () => {
    const s = open(); ride(s, 0, 30_000); expect(s.rider.s).toBeGreaterThan(made.start + 200);
    s.respawn(true); ride(s, -200, 700); s.respawn(); ride(s, 700, 800); expect(s.rider.s).toBeLessThan(made.start + 10);
  });
  it('waits for a late joiner and does not ride on while the tab was hidden', () => {
    const s = open({ lateMs: 5000 }); ride(s, 0, 4900); expect(s.rider.speed).toBe(0); ride(s, 4900, 9000); expect(s.rider.speed).toBeGreaterThan(3); const at = s.rider.s; s.update(60_000, still, []); expect(s.rider.s - at).toBeLessThan(1);
  });
  it('counts places by distance, then by time', () => {
    const s = open({ bots: 3 }); ride(s, 0, 20_000); expect(s.place([])).toEqual({ place: 4, of: 4 }); const p = person('mira', made); p.put(5, 1, 0); expect(s.place([p])).toEqual({ place: 4, of: 5 }); ride(s, 20_000, 21_000);
    s.bots.forEach((_, i) => expect(s.expectedFinish(i)).toBeGreaterThan(150_000));
  });
  it('counts by the official time of others, not by the moment at which their arrival was heard of', () => {
    const s = open({ bots: 0 }), p = person('mira', made); let ms = 16; s.update(ms, still, [p]); s.put(made.finish - 3, 1, 12); while (s.finished === null && ms < 5000) { ms += 1000 / 60; s.update(ms, still, [p]); } expect(s.finished).not.toBeNull();
    p.put(made.finish + 2, 1, 12); p.state.flags |= RiderFlags.Finished; s.update(ms += 200, still, [p]); expect(s.place([p]).place).toBe(1); s.finishes('mira', s.finished! - 90); expect(s.place([p]).place).toBe(2); s.finishes('mira', s.finished! + 90); expect(s.place([p]).place).toBe(1);
  });
});

describe('rivals', () => {
  it.each(worlds)('ride a clean, plausible run on the %s', (_, track) => {
    const n = 11, b = createBots(track, 21, n), o = Array.from({ length: n }, newNetState), last = Array.from({ length: n }, newNetState); let near = 99, push = 0, hand = 0, tuck = 0;
    const end = Math.max(...b.views.map((_, i) => b.finishMs(i)));
    for (let ms = 50; ms < end + 30_000; ms += 50) {
      for (let i = 0; i < n; i++) {
        b.at(i, ms, o[i]); const p = o[i], q = last[i]; expect(Number.isFinite(p.x + p.y + p.z + p.vx + p.yaw + p.board + p.lean)).toBe(true);
        if (ms > 50) { const v = Math.hypot(p.x - q.x, p.y - q.y, p.z - q.z) / 0.05; expect(v).toBeLessThan(31); expect(Math.abs(v - Math.hypot(p.vx, p.vy, p.vz))).toBeLessThan(1.5); }
        expect(Math.abs(p.lean)).toBeLessThanOrEqual(1); if (p.flags & RiderFlags.Pushing) push++; if (p.flags & RiderFlags.HandDown) { hand++; expect(p.slide).toBeGreaterThan(0.2); } if (p.crouch > 0.7) tuck++;
        Object.assign(q, p);
      }
      for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) near = Math.min(near, Math.hypot(o[i].x - o[j].x, o[i].z - o[j].z));
    }
    const t = b.views.map((_, i) => b.finishMs(i) / 1000); console.log(`  rivals: ${b.views.map((v, i) => `${v.name} ${Math.floor(t[i] / 60)}:${(t[i] % 60).toFixed(1).padStart(4, '0')}`).join('  ')}  closest ${near.toFixed(2)} m`);
    expect(near).toBeGreaterThan(0.6); expect(push).toBeGreaterThan(n * 10); expect(hand).toBeGreaterThan(100); expect(tuck).toBeGreaterThan(1000);
    expect(b.views[0].name).toBe('Nico'); expect(t[0]).toBe(Math.max(...t)); expect(t[0] / t[n - 1]).toBeGreaterThan(1.1);
  });
  it('are worked out only as far as somebody asks, and come out the same however he does', () => {
    let asked = 0; const track = Object.assign(Object.create(made) as typeof made, { at(at: number, o?: Parameters<typeof made.at>[1]) { asked++; return made.at(at, o); } }), n = 11, o = newNetState(), q = newNetState(); createBots(track, 1, n); asked = 0;
    for (const aliens of [false, true]) {
      asked = 0; const b = createBots(track, 21, n, aliens); b.at(0, 0, o); expect(asked).toBeLessThan(made.length + 100);                      // the whole race would ask for every place twenty times a second, for eleven riders
      const all = createBots(made, 21, n, aliens), end = Array.from({ length: n }, (_, i) => all.finishMs(i)), late = createBots(made, 21, n, aliens); late.at(3, 200_000, o); expect(late.clockAt(2, 900)).toBe(all.clockAt(2, 900));
      for (let ms = 0; ms < 330_000; ms += 1370) { b.more(2); for (let i = 0; i < n; i++) { all.at(i, ms, o); expect(ms >= b.finishBy(i, ms)).toBe(ms >= end[i]); expect(b.at(i, ms, q)).toEqual(o); expect(late.at(i, ms, q)).toEqual(o); } }
      for (let i = 0; i < n; i++) expect(b.finishMs(i)).toBe(end[i]);
    }
  });
  it('leave a finished rider alone in the parking lot, and no car appears out of nowhere in front of him', () => {
    const s = open({ bots: 11, traffic: 2 }), drive = createDriver(made, EXPERT); let close = 99, known = new Set<number>(), done = 0;
    for (let i = 1; i < 60 * 320; i++) {
      const t = i / 0.06; s.update(t, drive(s, t), []);
      if (s.finished !== null) { done++; if (s.rider.speed < 0.5) for (const b of s.bots) close = Math.min(close, Math.hypot(b.state.x - s.rider.x, b.state.z - s.rider.z)); for (const c of s.cars) if (!known.has(c.id)) expect(c.s).toBeLessThan(made.finish - 280); }
      known = new Set(s.cars.map(c => c.id));
    }
    expect(done).toBeGreaterThan(60 * 60); expect(close).toBeGreaterThan(0.9); expect(s.rider.speed).toBe(0); expect(s.bots.filter(b => b.finishMs !== null).length).toBe(11);
  });
  it('stay close in solo play by at most three percent, and never online', () => {
    const nominal = createBots(made, 11, 2), o = newNetState();
    for (const solo of [true, false]) { const s = open({ bots: 2, solo }); ride(s, 0, 100_000); nominal.at(0, s.clock, o); const t = nominal.clockAt(0, s.bots[0].state.s) / s.clock; if (solo) { expect(t).toBeGreaterThan(0.965); expect(t).toBeLessThan(1.001); } else expect(t).toBeCloseTo(1, 4); }
  });
});

describe('traffic', () => {
  it.each(worlds)('drives up the other lane of the %s, never into each other', (_, track) => {
    expect(createTraffic(track, 1, 0).count).toBe(0);
    for (const density of [1, 2] as const) {
      const t = createTraffic(track, 77, density); let low = 99, high = 0, most = 0, sum = 0, n = 0;
      for (let ms = 0; ms < 330_000; ms += 1000) {
        t.sample(ms); const c = [...t.cars].sort((a, b) => a.s - b.s); most = Math.max(most, c.length); sum += c.length; n++;
        c.forEach((a, i) => {
          if (i) expect(a.s - c[i - 1].s).toBeGreaterThan(2 * CAR.halfLength + 8); if (a.s < track.length - 150 && a.s > 60) { low = Math.min(low, a.speed); high = Math.max(high, a.speed); }
          expect(a.d).toBeLessThan(-1.5); expect(a.d - CAR.halfWidth).toBeGreaterThan(-track.halfWidth(a.s, -1) - 0.2); const p = track.at(a.s); expect(Math.sin(a.yaw) * -p.tx + Math.cos(a.yaw) * -p.tz).toBeGreaterThan(0.97); expect([a.x, a.y, a.z, a.pitch, a.roll, a.steer, a.wheel].every(Number.isFinite)).toBe(true);
        });
      }
      console.log(`  density ${density}: ${(sum / n).toFixed(1)} cars on the road, at most ${most}, ${low.toFixed(1)} to ${high.toFixed(1)} m/s`); expect(high).toBeLessThan(15.5); expect(high).toBeGreaterThan(12); expect(low).toBeGreaterThan(4); expect(low).toBeLessThan(10); expect(sum / n).toBeGreaterThan(density === 1 ? 4 : 9);
    }
  });
  it('leaves the starting grid alone around the signal, but shows up soon after it', () => {
    for (let seed = 1; seed < 60; seed++) {
      const t = createTraffic(made, seed, seed % 2 ? 1 : 2); let first = Infinity;
      for (let ms = -5000; ms < 40_000; ms += 250) { t.sample(ms); for (const c of t.cars) { if (ms < 12_000) expect(c.s).toBeGreaterThan(made.start + 50); if (c.s < made.start + 300) first = Math.min(first, ms); } }
      expect(first).toBeLessThan(26_000);
    }
  });
  it('moves smoothly', () => { const t = createTraffic(made, 5, 2), a = { ...t.cars[0] } as never as Parameters<typeof t.pose>[2], b = { ...a }; for (let ms = 0; ms < 60_000; ms += 100) for (let i = 0; i < 4; i++) if (t.pose(i, ms, a) && t.pose(i, ms + 10, b) && b.s > 5) expect(Math.hypot(b.x - a.x, b.z - a.z) / 0.01).toBeCloseTo(a.speed, 0); });
  /** Rides at a fixed offset and reports what the cars made of it. */
  const meet = (d: number) => { const s = open({ traffic: 2 }, plain, plainGround), all: GameEvent[] = []; for (let i = 1; i < 60 * 40 && !all.some(e => e.type === 'crash'); i++) { const r = s.rider, c = act({ steer: Math.max(-1, Math.min(1, (d - r.d) * 0.7 + r.yaw * 6)) }); all.push(...s.update(i / 0.06, c, []).map(e => ({ ...e }))); if (r.s > plain.finish - 20) break; } return all; };
  it('pays for a close pass, honks at a rider in the wrong lane and hits him', () => {
    const near = meet(-0.35), pass = near.filter(e => e.type === 'close_pass'); expect(pass.length).toBeGreaterThan(0); for (const p of pass) if (p.type === 'close_pass') { expect(p.points).toBeGreaterThanOrEqual(120); expect(p.points).toBeLessThanOrEqual(170); expect(p.gap).toBeLessThan(1.4); }
    expect(meet(2.6).some(e => e.type === 'close_pass' || e.type === 'horn')).toBe(false); const head = meet(-2.1); expect(head.some(e => e.type === 'horn')).toBe(true); expect(head.find(e => e.type === 'crash')).toMatchObject({ cause: 'car' }); expect(head.find(e => e.type === 'thrown')).toMatchObject({ id: 'me' }); expect(head.some(e => e.type === 'close_pass')).toBe(false);
  });
});

describe('other people', () => {
  it('give shelter, get overtaken and pay for the slingshot', () => {
    const p = person('mira'), s = open({ assist: 0 }, plain, plainGround); let v = 0, at = 60, side = 1.9; const all: GameEvent[] = []; let shelter = 0;
    for (let i = 1; i < 60 * 32; i++) {
      const ms = i / 0.06, r = s.rider; v = ms < 15_000 ? r.speed : r.speed - 2.5; at = ms < 15_000 ? r.s + 3 : at + v / 60;
      p.put(at, side, v); shelter = Math.max(shelter, r.draft); const goal = ms < 15_500 ? 1.9 : 0.6;
      all.push(...s.update(ms, act({ steer: Math.max(-1, Math.min(1, (goal - r.d) * 0.5 + r.yaw * 6)) }), [p]).map(e => ({ ...e })));
    }
    expect(shelter).toBeGreaterThan(0.8); expect(all.find(e => e.type === 'overtake')).toMatchObject({ id: 'mira', points: 100 }); expect(all.find(e => e.type === 'draft')).toBeDefined(); expect(all.some(e => e.type === 'crash')).toBe(false);
  });
  it('push each other apart when they touch, and only a violent hit throws somebody', () => {
    const touch = (across: number) => {
      const p = person('mira'), s = open({ assist: 0 }, plain, plainGround); let crash = false, bump = false, gap = 9;
      for (let i = 1; i < 60 * 12 && !crash; i++) { const ms = i / 0.06, r = s.rider, far = ms > 9000 ? Math.max(-0.2, 2.6 - across * (ms - 9000) / 1000) : 2.6; p.put(r.s + r.speed / 60, r.d + far, r.speed); if (ms > 9000 && far > 0) { p.state.vx += Math.cos(r.yaw) * across; p.state.vz -= Math.sin(r.yaw) * across; }
        for (const e of s.update(ms, act({ steer: Math.max(-1, Math.min(1, r.yaw * 6)) }), [p])) { crash ||= e.type === 'crash'; bump ||= e.type === 'bump'; } if (far > 0 && far < 0.7) gap = Math.min(gap, Math.abs(r.d - 1.9)); }
      return { crash, bump, gap };
    };
    const soft = touch(2); expect(soft.bump).toBe(true); expect(soft.crash).toBe(false); expect(touch(12).crash).toBe(true);
  });
  it('do not knock down whom they hit from behind, but go down when they run into somebody', () => {
    const chase = (behind: boolean) => {
      const p = person('mira'), s = open({ assist: 0 }, plain, plainGround); let crash = false, at = 0;
      for (let i = 1; i < 60 * 14 && !crash; i++) { const ms = i / 0.06, r = s.rider, v = behind ? r.speed + 10 : Math.max(0, r.speed - 10); at = ms < 9000 ? r.s + (behind ? -8 : 8) : at + v / 60; p.put(at, r.d + (ms < 9000 ? 0 : 0.02), ms < 9000 ? r.speed : v); for (const e of s.update(ms, act({ steer: Math.max(-1, Math.min(1, r.yaw * 6)) }), [p])) crash ||= e.type === 'crash'; }
      return crash;
    };
    expect(chase(true)).toBe(false); expect(chase(false)).toBe(true);
  });
});

describe('points', () => {
  it('pay slides by length and angle, more for linked ones, and nothing after a crash', () => {
    const s = open({}, plain, plainGround), all = ride(s, 0, 22_000, ms => { const t = ms / 1000; return act({ steer: Math.max(-1, Math.min(1, (1.7 - s.rider.d) * 0.4 + s.rider.yaw * 6)), tuck: t < 12 && s.rider.speed < 6, slide: (t > 14 && t < 14.6) || (t > 15.6 && t < 16.2) }); });
    const slides = all.filter(e => e.type === 'slide_end'); expect(slides.length).toBe(2); if (slides[0].type === 'slide_end' && slides[1].type === 'slide_end') { expect(slides[0].clean).toBe(true); expect(slides[0].points).toBeGreaterThan(20); expect(slides[1].points / slides[1].metres).toBeGreaterThan(slides[0].points / slides[0].metres * 1.2); }
    expect(s.rider.score).toBe(all.reduce((a, e) => a + ('points' in e ? (e.points as number) : 0), 0));
  });
  it('are announced by events, every single one', () => {
    const s = open({ bots: 3, traffic: 2, solo: true }), drive = createDriver(made, DECENT); let sum = 0; for (let i = 1; s.finished === null && i < 60 * 360; i++) for (const e of s.update(i / 0.06, drive(s, i / 0.06), [])) if ('points' in e) sum += e.points as number; expect(s.finished).not.toBeNull(); expect(s.rider.score).toBe(sum); expect(sum).toBeGreaterThan(800);
  });
});
