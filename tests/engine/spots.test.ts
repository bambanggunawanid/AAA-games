import { describe, expect, it } from 'vitest';
import { createSpots } from '../../src/engine/spots.ts';
import { F, FRAME_FLOATS } from '../../src/engine/wgsl/common.ts';
import { type V3, m4 } from '../../src/engine/math.ts';

const lamp = (x: number, y: number, z: number, power: number, d: V3 | null) => [x, y, z, 60, power, power, power, d ? 0.8 : -2, ...(d ?? [0, -1, 0]), d ? 0.97 : -1.5];
const eye: V3 = [0, 2, -3], ahead: V3 = [0, 0, 1], hero: V3 = [0, 0, 0];
const run = (most: number, lamps: number[][], s = createSpots(), fresh = true) => { const fu = new Float32Array(FRAME_FLOATS), list = new Float32Array(24 * 12); lamps.forEach((l, i) => list.set(l, i * 12)); s.place(fu, list, lamps.length, most, eye, ahead, hero, 1 / 60, fresh); return { fu, s }; };
/** The x of every lamp that shines. */
const shining = (fu: Float32Array) => Array.from({ length: fu[F.night + 1] }, (_, i) => fu.subarray(F.lamps + i * 12)).filter(a => a[3] > 0).map(a => a[0]);

describe('lamps that throw shadows', () => {
  const head = lamp(0, 1.5, 0.2, 44, [0, -0.1, 0.995]), other = lamp(1, 1.5, 9, 30, [0, -0.1, 0.995]), car = lamp(-2, 0.7, 40, 62, [0, -0.04, -0.999]), window_ = lamp(8, 2, 12, 20, null);
  it('puts the head lamp of the player first and loses none of the others', () => {
    const { fu, s } = run(1, [car, other, window_, head]); expect(fu[F.lamps]).toBe(0); expect(fu[F.lamps + 2]).toBeCloseTo(0.2); expect(s.on).toEqual([true, false, false, false]); expect(shining(fu).sort()).toEqual([-2, 0, 1, 8]); expect(fu[F.spot]).toBe(1);
  });
  it('treats lamps that are carried, whose reach comes with a minus, like all others', () => {
    const minus = (l: number[]) => l.map((v, i) => (i === 3 ? -v : v)), a = run(4, [head, car, other]), b = run(4, [head, car, other].map(minus)); expect(b.s.on).toEqual(a.s.on); expect(b.s.views).toEqual(a.s.views); expect([...b.fu.subarray(F.spot, F.spot + 16)]).toEqual([...a.fu.subarray(F.spot, F.spot + 16)]);
  });
  it('never gives a place to a lamp that shines all around, and marks empty places', () => {
    const { fu, s } = run(4, [window_, head]); expect(s.on.filter(Boolean)).toHaveLength(1); expect(shining(fu).sort()).toEqual([0, 8]); expect(fu[F.spot + 4]).toBe(0);
  });
  it('sees what the lamp shines at', () => {
    const { s } = run(1, [head]), c = m4.clip(s.views[0], [0, 0.5, 10]); expect(Math.abs(c[0] / c[3])).toBeLessThan(0.05); expect(c[2] / c[3]).toBeGreaterThan(0); expect(c[2] / c[3]).toBeLessThan(1); expect(m4.clip(s.views[0], [0, 1.5, -1])[3]).toBeLessThan(0);
  });
  it('keeps every lamp at its place while the list changes order, also when it is shorter than the places', () => {
    const { s } = run(4, [head, car, other]), a = run(4, [other, head, car], s, false).fu, b = run(4, [car, other, head], s, false).fu; for (let k = 0; k < 4; k++) expect(a[F.lamps + k * 12]).toBe(b[F.lamps + k * 12]);
    const c = run(4, [other], s, false).fu; expect(shining(c)).toEqual([1]);
  });
  it('does not lose the shadows of a fast rider in a long frame, nor to somebody who follows close behind', () => {
    // 28 m/s with one frame of 80 ms, and fifteen pictures a second with a second rider two metres behind
    for (const [most, steps] of [[1, [16, 16, 16, 80, 16, 16]], [1, Array(12).fill(66)], [4, [16, 16, 80, 16]], [4, Array(12).fill(66)]] as [number, number[]][]) {
      const s = createSpots(), fu = new Float32Array(FRAME_FLOATS), list = new Float32Array(24 * 12); let z = 0;
      steps.forEach((ms, n) => {
        z += 0.028 * ms; [lamp(0.3, 1.5, z - 2, 30, [0, -0.1, 0.995]), lamp(0, 1.5, z, 44, [0, -0.1, 0.995])].forEach((l, i) => list.set(l, i * 12)); s.place(fu, list, 2, most, [0, 2, z - 3], ahead, [0, 0, z], ms / 1000, n === 0);
        expect([most, n, fu[F.lamps], fu[F.spot]]).toEqual([most, n, 0, 1]); if (most > 1) expect(fu[F.spot + 4]).toBe(1);
      });
    }
  });
  it('costs nothing by day or when it is off', () => { const { fu, s } = run(0, [head, car]); expect(s.on.includes(true)).toBe(false); expect(shining(fu).sort()).toEqual([-2, 0]); expect(run(4, []).s.on.includes(true)).toBe(false); });
});
