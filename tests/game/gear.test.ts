/** Longboard, wheel shoes, jet board and hoverboard, and what the stats of a character change. */
import { describe, expect, it, vi } from 'vitest';
import { RiderFlags } from '../../src/net/types.ts';
import { createHazards } from '../../src/game/obstacles.ts';
import { createRider } from '../../src/game/rider.ts';
import { characterOf, type GearId, type Stats } from '../../src/game/roster.ts';
import type { Controls, GameEvent } from '../../src/game/types.ts';
import { createTrack } from '../../src/game/track.ts';
import { DT, T, tuneOf } from '../../src/game/tuning.ts';
import { DECENT, ride } from './drivers.ts';
import { act, plainData, type Plain } from './plain.ts';
import { syntheticGround } from './synthetic.ts';
import { worlds } from './world.ts';

vi.setConfig({ testTimeout: 120_000 });                        // whole races, on a machine that may be busy

const EVEN: Stats = { speed: 3, grip: 3, push: 3, balance: 3 };
function on(gear: GearId, o: { v?: number; d?: number; stats?: Partial<Stats> } & Plain = {}) {
  const track = createTrack(plainData(o)), events: GameEvent[] = [], r = createRider(track, syntheticGround(track), createHazards([]), 0, { emit: e => events.push(e), slideEnd() {}, air() {} }, tuneOf({ ...EVEN, ...o.stats }, gear));
  r.place(100, o.d ?? 1.7, o.v ?? 20);
  const run = (seconds: number, c: Partial<Controls> = {}, until?: () => boolean) => { const n = Math.round(seconds / DT); for (let i = 0; i < n; i++) { r.step(act(c), 0); if (until?.()) return (i + 1) * DT; } return n * DT; };
  run(2 * DT); return { ...r, events, run };
}

describe('stats', () => {
  it('a 3/3/3/3 rider on a longboard rides with the very same numbers as before', () => { expect(tuneOf(EVEN, 0)).toEqual(T); expect(tuneOf(characterOf(0).stats, 0)).toEqual(T); });
  it('change drag, grip, stride and balance by the promised share', () => {
    const t = tuneOf({ speed: 5, grip: 1, push: 4, balance: 5 }, 0); expect(t.cdaTuck).toBeCloseTo(T.cdaTuck * 0.95, 9); expect(t.gripRoad).toBeCloseTo(T.gripRoad * 0.95, 9); expect(t.gripTuck / t.gripRoad).toBeCloseTo(T.gripTuck / T.gripRoad, 9); expect(t.pushGain).toBeCloseTo(T.pushGain * 1.1, 9); expect(t.shaky).toBeCloseTo(0.72, 9); expect(t.mass).toBe(T.mass);
    const v = (speed: number) => { const L = on(0, { stats: { speed }, v: 24 }); L.run(10, { tuck: true }); return L.st.speed; }; expect(v(5)).toBeGreaterThan(v(3)); expect(v(3)).toBeGreaterThan(v(2));
  });
});

describe('gear', () => {
  it('wheel shoes stride up to 11 m/s, every 0.62 s, and shake in a fast tuck without throwing anybody', () => {
    const S = on(1, { v: 0, grade: 0.03 }), B = on(0, { v: 0, grade: 0.03 }), a = S.run(30, { tuck: true }, () => S.st.speed > 10), b = B.run(30, { tuck: true }, () => B.st.speed > 10); expect(a).toBeLessThan(b * 0.6);
    const n = S.events.filter(e => e.type === 'push').length; expect(a / (n - 0.5)).toBeGreaterThan(0.58); expect(a / (n - 0.5)).toBeLessThan(0.7);
    const F = on(1, { v: 26, grade: 0.14 }), G = on(0, { v: 26, grade: 0.14 }); F.run(12, { tuck: true }); G.run(12, { tuck: true }); expect(F.st.crash).toBeNull(); expect(F.st.wobble).toBeGreaterThan(0.3); expect(G.st.wobble).toBeLessThan(0.1); expect(F.st.speed).toBeLessThan(G.st.speed);
  });
  it('wheel shoes stop harder in a slide than a longboard, turn less, and put no glove down', () => {
    const go = (gear: GearId) => { const L = on(gear, { v: 22, d: 0, count: 3000 }), t = L.run(8, { slide: true }, () => L.st.speed < 6), C = on(gear, { v: 18, d: 0, count: 3000 }), y = C.q.yaw; C.run(0.9, { slide: true, steer: 0.8 }); return { t, turn: Math.abs(C.q.yaw - y), glove: L.events.some(e => e.type === 'glove') || C.st.hand !== 0 || (C.st.flags & RiderFlags.HandDown) !== 0 }; };
    const s = go(1), b = go(0), h = go(3); console.log(`  slide from 22 to 6 m/s: longboard ${b.t.toFixed(2)} s, shoes ${s.t.toFixed(2)} s, hoverboard ${h.t.toFixed(2)} s`); expect(s.t).toBeLessThan(b.t * 0.9); expect(h.t).toBeGreaterThan(b.t * 1.15); expect(s.turn).toBeLessThan(b.turn); expect([s.glove, b.glove, h.glove]).toEqual([false, true, false]);
  });
  it('the jet board burns a tank in 2.5 s of tuck and fills it in 7 s', () => {
    const J = on(2, { v: 16 }), B = on(0, { v: 16 }), t = J.run(10, { tuck: true }, () => J.q.fuel === 0); expect(t).toBeCloseTo(2.5, 1); expect(J.st.flags & RiderFlags.Jet).toBeTruthy(); B.run(t, { tuck: true }); expect(J.st.speed - B.st.speed).toBeGreaterThan(3);
    J.run(1, { tuck: true }); expect(J.st.flags & RiderFlags.Jet).toBe(0); expect(J.run(12, {}, () => J.q.fuel === 1)).toBeCloseTo(6, 0); J.run(0.1, { tuck: true }); expect(J.st.flags & RiderFlags.Jet).toBeTruthy();
  });
  it('the hoverboard loses nothing on gravel and grass and is never thrown off there', () => {
    const v = (d: number, gear: GearId) => { const L = on(gear, { v: 14, d, count: 3000 }); L.run(2.4); return { v: L.st.speed, crash: L.st.crash, wob: L.st.wobble }; };
    expect(Math.abs(v(8, 3).v - v(1.7, 3).v)).toBeLessThan(0.8); expect(v(5, 3).wob).toBeLessThan(0.05); expect(v(8, 3).crash).toBeNull(); expect(v(8, 0).v).toBeLessThan(v(8, 3).v - 4);
    const L = on(3, { v: 0 }); L.start(); L.run(3); expect(L.st.speed).toBeGreaterThan(2); expect(L.events.some(e => e.type === 'push')).toBe(false);
  });
  it.each(worlds)('no gear is more than 6 %% from the longboard on the %s for a decent rider', (name, track, ground) => {
    const time = (gear: GearId, who: number) => ride(track, ground, [], { who, gear, solo: false, seed: 1 }, DECENT).time, board = time(0, 0), all = [time(1, 0), time(2, 0), time(3, 6), time(3, 7)];
    console.log(`  ${name}: longboard ${board.toFixed(1)} s, shoes ${all[0].toFixed(1)}, jets ${all[1].toFixed(1)}, hoverboard ${all[2].toFixed(1)} (Zix) ${all[3].toFixed(1)} (Brugg)`); for (const t of all) expect(Math.abs(t / board - 1)).toBeLessThan(0.06);
  });
});
