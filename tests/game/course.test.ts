/** The skill curve, ridden through the public Session interface: who reads the road must be clearly quicker than who drags slides. */
import { describe, expect, it, vi } from 'vitest';
import { createBots, newNetState } from '../../src/game/bots.ts';
import { createHazards } from '../../src/game/obstacles.ts';
import { createSession } from '../../src/game/session.ts';
import type { OtherRider } from '../../src/game/types.ts';
import { createDriver, DECENT, describe1, DRAGGER, EXPERT, NOVICE, ride, type Report, type Skill } from './drivers.ts';
import { made, madeGround, outlineOf, real, realGround, realThings, worlds } from './world.ts';

vi.setConfig({ testTimeout: 90_000 });                         // whole races, on a machine that may be busy

const WHO: [string, Skill][] = [['novice', NOVICE], ['decent', DECENT], ['dragger', DRAGGER], ['expert', EXPERT]];

describe.each(worlds)('drivers on the %s', (name, track, ground) => {
  const runs: Record<string, Report> = {};
  it.each(WHO)('%s gets down without a broken number', (who, skill) => {
    runs[who] = ride(track, ground, [], {}, skill, who); console.log(`  ${name}: ${describe1(runs[who])}`);
    expect(runs[who].time).toBeGreaterThan(150); expect(runs[who].time).toBeLessThan(420);
  });
  it('are ordered by skill, and dragging slides does not pay', () => {
    const { novice, decent, dragger, expert } = runs; expect(expert.time).toBeLessThan(decent.time - 8); expect(decent.time).toBeLessThan(novice.time - 20); expect(decent.time).toBeLessThan(dragger.time - 5); expect(expert.top).toBeGreaterThan(novice.top + 4);
  });
});

describe.skipIf(!real)('targets on the real road', () => {
  it('novice 4:30 to 5:30 with a crash or two, decent about 3:50, expert about 3:25 at 26 to 29 m/s and without a crash', () => {
    const go = (k: Skill, seed: number) => ride(real!, realGround!, realThings, { bots: 3, traffic: 1, seed }, k, '', 60, seed), mean = (r: Report[]) => r.reduce((a, b) => a + b.time, 0) / r.length;
    const n = [1, 2, 3].map(i => go(NOVICE, i)), d = [1, 2, 3].map(i => go(DECENT, i)), e = [1, 2, 3].map(i => go(EXPERT, i));
    expect(mean(n)).toBeGreaterThan(265); expect(mean(n)).toBeLessThan(335); for (const r of n) expect(r.crashes.length).toBeLessThanOrEqual(3);
    expect(mean(d)).toBeGreaterThan(220); expect(mean(d)).toBeLessThan(242); expect(mean(e)).toBeGreaterThan(198); expect(mean(e)).toBeLessThan(213);
    for (const r of e) { expect(r.top).toBeGreaterThan(25.8); expect(r.top).toBeLessThan(29.5); expect(r.crashes.length).toBe(0); }
  });
});

describe.skipIf(!realThings.length)('what stands beside the real road', () => {
  it('leaves the asphalt clear, and no rival touches any of it', () => {
    const track = real!, solid = createHazards(realThings), bots = createBots(track, 9, 11), st = newNetState(); let near = 99, touched = 0;
    for (const o of realThings) for (const [x, z] of outlineOf(o)) { const p = track.project(x, z, 2000); if (p.s > 2 && p.s < track.length - 2) near = Math.min(near, Math.abs(p.d) - track.halfWidth(p.s, p.d)); }
    for (let i = 0; i < 11; i++) for (let t = 0; t < bots.finishMs(i) + 15_000; t += 80) { bots.at(i, t, st); if (solid.hit(st.x, st.y, st.z, 0.3)) touched++; }
    console.log(`  ${realThings.length} solid things beside the road, the nearest ${near.toFixed(2)} m beyond the asphalt`); expect(near).toBeGreaterThan(0.24); expect(touched).toBe(0);
  });
});

describe('cost', () => {
  it('one update of a full race takes well under 0.3 ms', () => {
    const s = createSession(made, madeGround, [], { seed: 5, bots: 11, traffic: 2, gridIndex: 0, assist: 0.5, solo: false }), drive = createDriver(made, DECENT);
    const people: OtherRider[] = Array.from({ length: 8 }, (_, i) => ({ id: `p${i}`, name: `p${i}`, bot: false, state: newNetState() })); let sum = 0, worst = 0, n = 0; const all: number[] = [];
    for (let i = 1; i < 60 * 120; i++) {
      const ms = i / 0.06, c = drive(s, ms); people.forEach((p, j) => { Object.assign(p.state, s.bots[j].state); p.state.x += 1.5; });
      const t = performance.now(); s.update(ms, c, people); const d = performance.now() - t; if (i > 600) { sum += d; n++; all.push(d); worst = Math.max(worst, d); }
    }
    all.sort((a, b) => a - b); console.log(`  update(): mean ${(sum / n).toFixed(4)} ms, 99 % under ${all[Math.floor(n * 0.99)].toFixed(4)} ms, worst ${worst.toFixed(2)} ms`); expect(all[n >> 1]).toBeLessThan(0.3); expect(sum / n).toBeLessThan(0.3);
  });
});
