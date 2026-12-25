import { describe, expect, it } from 'vitest';
import { random } from '../../src/game/math.ts';
import { collectObstacles, createHazards, type InstanceData } from '../../src/game/obstacles.ts';
import { ridingLine } from '../../src/game/line.ts';
import { createRoadView } from '../../src/game/ahead.ts';
import { createTrack } from '../../src/game/track.ts';
import { TrackFlag } from '../../src/game/types.ts';
import { plainData } from './plain.ts';
import { outlineOf, worlds } from './world.ts';

describe.each(worlds)('%s', (_, track) => {
  const c = track.data.cols, side = (s: number, d: number) => { const p = track.at(s), l = 1 / Math.hypot(p.tx, p.tz); return { x: p.x - p.tz * l * d, z: p.z + p.tx * l * d }; };

  it('goes through its samples with a continuous direction', () => {
    for (let i = 5; i < track.data.count - 5; i += 37) { const p = track.at(i * track.data.step); expect(p.x).toBeCloseTo(c.x[i], 6); expect(p.y).toBeCloseTo(c.y[i], 6); expect(p.z).toBeCloseTo(c.z[i], 6); }
    let last = track.at(1), worst = 0;
    for (let s = 1.05; s < track.length - 1; s += 0.05) { const p = track.at(s); worst = Math.max(worst, Math.hypot(p.tx - last.tx, p.ty - last.ty, p.tz - last.tz)); last = p; }
    expect(worst).toBeLessThan(0.012);                         // less than the tightest bend turns within 5 cm, plus rounding of the file
  });
  it('has unit vectors that stand square on each other, right = tangent x up', () => {
    for (let s = 0; s < track.length; s += 53) {
      const p = track.at(s), dot = (a: number[], b: number[]) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], t = [p.tx, p.ty, p.tz], r = [p.rx, p.ry, p.rz], n = [p.nx, p.ny, p.nz];
      for (const v of [t, r, n]) expect(dot(v, v)).toBeCloseTo(1, 9);
      expect(dot(t, r)).toBeCloseTo(0, 9); expect(dot(t, n)).toBeCloseTo(0, 9); expect(dot(r, n)).toBeCloseTo(0, 9); expect(p.ny).toBeGreaterThan(0.9);
      expect(p.rx * -p.tz + p.rz * p.tx).toBeGreaterThan(0.9);
    }
  });
  it('finds the way back from world to road', () => {
    const rnd = random(3); let worst = 0;
    for (let i = 0; i < 4000; i++) {
      const s = 5 + rnd() * (track.length - 10), d = (rnd() - 0.5) * 14, q = side(s, d), p = track.project(q.x, q.z, s + (rnd() - 0.5) * 6);
      worst = Math.max(worst, Math.abs(p.s - s), Math.abs(p.d - d));
    }
    expect(worst).toBeLessThan(0.02);
  });
  it('finds it with a hint that is far off', () => {
    const rnd = random(4);
    for (let i = 0; i < 300; i++) { const s = 20 + rnd() * (track.length - 40), d = (rnd() - 0.5) * 6, q = side(s, d), p = track.project(q.x, q.z, rnd() * track.length); expect(Math.abs(p.s - s)).toBeLessThan(0.05); expect(Math.abs(p.d - d)).toBeLessThan(0.05); }
  });
  it('lies in the bank plane, and the shoulder falls 5 % from it', () => {
    for (let s = 40; s < track.length; s += 97) for (const m of [-1, 1]) {
      const p = track.at(s), hw = m < 0 ? p.hwl : p.hwr, plane = (d: number) => p.y - d * Math.tan(p.bank);
      expect(track.surfaceY(s, m * 2)).toBeCloseTo(plane(m * 2), 6); expect(track.surfaceY(s, m * (hw + 2))).toBeCloseTo(plane(m * (hw + 2)) - (p.flags & TrackFlag.Bridge ? 0 : 0.1), 6);
    }
  });
  it('has a curvature without noise', () => {
    let jerk = 0, top = 0; for (let s = 1; s < track.length - 1; s++) { const k = track.at(s).kappa; top = Math.max(top, Math.abs(k)); jerk = Math.max(jerk, Math.abs(k - track.at(s - 1).kappa)); }
    expect(top).toBeGreaterThan(0.03); expect(top).toBeLessThan(0.12); expect(jerk).toBeLessThan(0.009);
  });
  it('gives a riding line that stays in the riders lane and is quicker than the lane centre', () => {
    const line = ridingLine(track); let own = 0, lane = 0;
    for (let s = track.start; s < track.finish; s++) {
      expect(line.d[s]).toBeGreaterThan(-0.4); expect(line.d[s]).toBeLessThan(track.halfWidth(s, 1) - 0.9); expect(Number.isFinite(line.v[s])).toBe(true);
      const k = track.kappaAt(s); own += 1 / Math.min(26, line.v[s]); lane += 1 / Math.min(26, Math.sqrt(0.95 * 9.81 / Math.max(1e-4, Math.abs(k / (1 - k * 1.7)))));
    }
    expect(own).toBeLessThan(lane);
  });
  it('draws the road ahead and warns before a bend that is too tight for the speed', () => {
    const view = createRoadView(track); let tight = 0, k = 0; for (let s = 100; s < track.finish; s++) if (Math.abs(track.kappaAt(s)) > k) { k = Math.abs(track.kappaAt(s)); tight = s; }
    view.update({ s: tight - 60, speed: 10 }); const calm = view.worst; view.update({ s: tight - 40, speed: 26 });
    expect(calm).toBeLessThan(0.3); expect(view.worst).toBeGreaterThan(0.9); expect(view.road[1]).toBeCloseTo(0, 5); expect(view.road[3]).toBeGreaterThan(3); expect([...view.road, ...view.heat].every(Number.isFinite)).toBe(true);
  });
});

describe('signs', () => {
  it('kappa is positive where the road turns right', () => {
    const t = createTrack(plainData({ kappa: () => 1 / 50 })); expect(t.at(200).kappa).toBeCloseTo(1 / 50, 3);
    const a = t.at(200), b = t.at(210); expect((b.x - a.x) * -a.tz + (b.z - a.z) * a.tx).toBeGreaterThan(0);
  });
});

describe('obstacles', () => {
  const track = createTrack(plainData()), types = ['oak_a', 'shrub_sage', 'rock_b', 'cliff_a', 'pole', 'arch_start'];
  const put = (list: { type: number; s: number; d: number; scale?: number; yaw?: number }[]): InstanceData => ({
    types, pos: list.flatMap(o => { const p = track.at(o.s); return [p.x - p.tz * o.d, p.y, p.z + p.tx * o.d].map(v => Math.round(v * 100)); }),
    quat: list.flatMap(o => [0, Math.round(Math.sin((o.yaw ?? 0) / 2) * 32767), 0, Math.round(Math.cos((o.yaw ?? 0) / 2) * 32767)]), scale: list.map(o => (o.scale ?? 1) * 1000), type: list.map(o => o.type),
  });
  it('keeps what is solid and near, sized by model and scale', () => {
    const o = collectObstacles(put([{ type: 0, s: 100, d: 9, scale: 1.5 }, { type: 1, s: 110, d: 6, scale: 0.4 }, { type: 2, s: 120, d: -7, scale: 2 }, { type: 0, s: 130, d: 60 }, { type: 4, s: 140, d: 6 }]), types, track);
    expect(o.map(p => p.kind)).toEqual(['tree', 'rock', 'pole']); expect(o[0].r).toBeCloseTo(0.675, 2); expect(o[1].r).toBeCloseTo(1.3, 2); expect(o[2].r).toBeLessThan(0.2);
  });
  it('makes a cliff one box and never reaches over the asphalt', () => {
    const o = collectObstacles(put([{ type: 3, s: 200, d: 8, yaw: Math.PI / 2 }, { type: 3, s: 300, d: 5, yaw: Math.PI / 2 }, { type: 5, s: 400, d: 0 }]), types, track);
    expect(o.filter(p => p.kind === 'cliff').length).toBe(2); expect(o.filter(p => p.kind === 'pole').length).toBe(2);
    for (const p of o) for (const [x, z] of outlineOf(p)) expect(Math.abs(track.project(x, z, 200).d)).toBeGreaterThan(4.14);
  });
  it('leaves the road clear between the legs of the arch, and closes both sides', () => {
    const h = createHazards(collectObstacles(put([{ type: 5, s: 400, d: 0 }]), types, track)), p = track.at(400), at = (d: number) => h.hit(p.x - p.tz * d, p.y, p.z + p.tx * d, 0.3);
    for (let d = -5; d <= 5; d += 0.25) expect(at(d)).toBeNull(); for (const d of [-7, -6.3, -5.6, 5.6, 6.3, 7]) expect(at(d)?.kind).toBe('pole');
  });
  it('counts a parked car once, not again for each of its wheels', () => {
    const names = ['van', 'van/wheel_fl', 'van/wheel_rr'], one = collectObstacles(put([{ type: 0, s: 200, d: 11 }]), names, track), all = collectObstacles(put([{ type: 0, s: 200, d: 11 }, { type: 1, s: 201, d: 10 }, { type: 2, s: 199, d: 12 }]), names, track); expect(one.length).toBe(1); expect(all).toEqual(one);
  });
  it('knows parked cars along their whole length, names what was hit, and lets riders roll over small stones', () => {
    const names = ['wagon', 'haybale', 'rock_c'], list = collectObstacles(put([{ type: 0, s: 200, d: 11 }, { type: 1, s: 300, d: 7.6, yaw: Math.PI / 2 }, { type: 2, s: 320, d: 6, scale: 0.3 }, { type: 2, s: 330, d: 6, scale: 0.6 }]), names, track), h = createHazards(list);
    // only somebody who lies there feels the small one
    expect(list.filter(o => o.kind === 'rock' && !o.low).length).toBe(1); const small = list.find(o => o.low)!; expect(small.kind).toBe('rock'); expect(h.near(small.x, small.z)).not.toContain(small); expect(h.under(small.x, small.z)).toContain(small); expect(h.hit(small.x, small.y, small.z, 0.3)).toBeNull();
    expect(list.find(o => Math.abs(track.project(o.x, o.z, 300).s - 300) < 1)?.what).toBe('the hay bales');
    for (let s = 197.8; s < 202.3; s += 0.3) { const p = track.at(s); expect(h.hit(p.x - p.tz * 10, p.y, p.z + p.tx * 10, 0.3)?.what).toBe('a parked car'); }
  });
  it('answers which one a body touches', () => {
    const h = createHazards(collectObstacles(put([{ type: 0, s: 100, d: 9 }, { type: 4, s: 140, d: 6 }]), types, track)), p = track.at(140);
    expect(h.hit(p.x - p.tz * 6.2, p.y, p.z + p.tx * 6.2, 0.3)?.kind).toBe('pole'); expect(h.hit(p.x - p.tz * 7, p.y, p.z + p.tx * 7, 0.3)).toBeNull(); expect(h.hit(p.x - p.tz * 6, p.y + 12, p.z + p.tx * 6, 0.3)).toBeNull();
  });
});
