import { describe, expect, it } from 'vitest';
import { createSpots } from '../../src/engine/spots.ts';
import { F, FRAME_FLOATS } from '../../src/engine/wgsl/common.ts';
import { LAMPS, LIGHT } from '../../src/engine/wgsl/light.ts';
import { type V3, m4 } from '../../src/engine/math.ts';

const lamp = (x: number, y: number, z: number, power: number, d: V3 | null) => [x, y, z, 60, power, power, power, d ? 0.8 : -2, ...(d ?? [0, -1, 0]), d ? 0.97 : -1.5];
const eye: V3 = [0, 2, -3], ahead: V3 = [0, 0, 1], hero: V3 = [0, 0, 0];
const run = (most: number, lamps: number[][], s = createSpots(), fresh = true) => { const fu = new Float32Array(FRAME_FLOATS), list = new Float32Array(24 * 12); lamps.forEach((l, i) => list.set(l, i * 12)); s.place(fu, list, lamps.length, most, eye, ahead, hero, 1 / 60, fresh); return { fu, s }; };
/** The x of every lamp that shines. */
const shining = (fu: Float32Array) => Array.from({ length: fu[F.night + 1] }, (_, i) => fu.subarray(F.lamps + i * 12)).filter(a => a[3] > 0).map(a => a[0]);

describe('the light of lamps close by', () => {
  it('asks for their shadows in the full way, and has none of its own', () => { const own = (code: string) => /fn lampLight\([\s\S]*?\n\}\n/.exec(code)![0]; expect(own(LIGHT)).toContain('seen = lampSeen(i, p, n, l, noise);'); expect(own(LIGHT)).not.toContain('let seen = 1.0;'); expect(own(LAMPS)).toContain('let seen = 1.0;'); expect(LAMPS).not.toContain('lampSeen'); });
  /** What the rule of the shader makes of `n` equal lamps at `far` metres, whose light meets something quite white at an angle with the cosine `nl`. `flat`: it is level ground, like the road. Light in the picture. */
  const [knee, slope, most] = [/max\(e0 - ([\d.]+), 0\.0\)/, /over \/ \(1\.0 \+ ([\d.]+) \* over\)/, /min\(1\.0, ([\d.]+) \/ max\(sum/].map(r => +r.exec(LAMPS)![1]);
  const light = (n: number, far: number, exposure: number, nl = 1, flat = false) => { const wrapped = Math.max(0, (nl + 0.12) / 1.12), part = flat ? wrapped : 1, e0 = 42 * exposure / (far * far + 1) * part, over = Math.max(e0 - knee, 0), e1 = Math.min(e0, knee) + over / (1 + slope * over), sum = n * e1 * wrapped / Math.max(part, 1e-3); return sum * Math.min(1, most / Math.max(sum, 1e-3)) / Math.PI; };
  it('is worked out as this test does it', () => { for (const line of ['mix(1.0, wrapped, smoothstep(0.75, 0.97, n.y))', '* k0 * part * frame.lens.w;', 'sum += seen * e1 * wrapped / max(part, 1e-3);']) expect(LAMPS).toContain(line); });
  it('keeps the colours of a rider with one, two or three lamps right behind, however far the picture is opened up', () => { for (const n of [1, 2, 3]) for (const exposure of [0.62, 1, 2]) for (const far of [0.5, 1, 2, 4]) for (const flat of [false, true]) expect(light(n, far, exposure, 1, flat), `${n} lamps ${far} m`).toBeLessThan(1.5); expect(light(3, 1, 2)).toBeGreaterThan(1); });
  it('fades softly on a body, from where it faces the lamp to where it turns away: neither flat nor with a hard edge', () => { for (const far of [0.5, 1, 2, 4]) { const all = light(1, far, 2); let was = all; for (let nl = 0.98; nl > -0.12; nl -= 0.02) { const now = light(1, far, 2, nl); expect((was - now) / all).toBeGreaterThan(-1e-9); expect((was - now) / all).toBeLessThan(0.03); was = now; } expect(was / all).toBeLessThan(0.03); expect(light(1, far, 2, 0.5) / all).toBeLessThan(0.65); expect(light(1, far, 2, 0.5) / all).toBeGreaterThan(0.45); } });
  it('leaves the road alone that a head lamp only brushes', () => { for (const [far, nl] of [[6, 0.25], [10, 0.15], [20, 0.08]]) { const plain = 42 * 2 / (far * far + 1) * (nl + 0.12) / 1.12 / Math.PI; expect(light(1, far, 2, nl, true) / plain, `${far} m`).toBeGreaterThan(0.97); } });
});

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
