import { describe, expect, it } from 'vitest';
import { createLights } from '../../src/app/lights.ts';
import type { Engine } from '../../src/engine/engine.ts';
import type { V3 } from '../../src/engine/math.ts';

/** The list of lamps that a frame hands to the engine: power (red) and place along the road, in order. */
const list = (lite: boolean, add: (l: ReturnType<typeof createLights>) => void, eye: V3 = [0, 2, -3]) => {
  let out: { red: number; x: number; z: number; reach: number }[] = [];
  const engine = { late: [], quality: { lite }, enriched: false, night: true, glows: { orb() {}, cone() {} }, shared: { scene: { instances: { file: { count: 0, types: [], type: [], pos: [], quat: [] } } } }, lamps(f: Float32Array, n: number) { out = Array.from({ length: n }, (_, i) => ({ red: f[i * 12 + 4], x: f[i * 12], z: f[i * 12 + 2], reach: f[i * 12 + 3] })); } } as unknown as Engine;
  const l = createLights(engine); l.begin(eye, [0, 0, 1], 0); add(l); l.end(); return out;
};
const WHITE = [1, 1, 1], head = (l: ReturnType<typeof createLights>, x: number, z: number, own = false) => l.add([x, 1.6, z], WHITE, own ? 44 : 30, 78, [0, -0.1, 0.995], 29, own), full = 44 * 42;

describe('lamps in a crowd', () => {
  it('never put out the own lamp, however many others are close, and it comes first', () => {
    for (const lite of [true, false]) for (const n of [0, 6, 7, 8, 15, 40]) {
      const got = list(lite, l => { for (let i = 0; i < n; i++) head(l, (i & 1) * 2 - 1, 4 + (i >> 1) * 4); head(l, 0, 0, true); });
      expect([lite, n, got.length]).toEqual([lite, n, Math.min(lite ? 8 : 24, n + 1)]); expect(got[0].z).toBe(0); expect(got[0].red).toBeCloseTo(full, 0); if (n > 3) expect(got.filter(g => g.red > 200).length).toBeGreaterThan(3);
    }
  });
  it('say whether they are carried: those must not burn out what is right before them', () => { expect(list(true, l => { head(l, 0, 0, true); head(l, 3, 5); }).map(g => g.reach)).toEqual([-78, -78]); });
  it('change smoothly while the field moves', () => {
    const at = (shift: number) => list(true, l => { for (let i = 0; i < 12; i++) head(l, (i & 1) * 2 - 1, 3 + i * 3.7 + (i === 6 ? shift : 0)); head(l, 0, 0, true); }), power = (g: ReturnType<typeof at>, x: number, z: number) => g.find(q => Math.abs(q.x - x) < 0.01 && Math.abs(q.z - z) < 0.01)?.red ?? 0;
    for (let s = -9; s < 9; s += 0.5) { const a = at(s), b = at(s + 0.5); for (let i = 0; i < 12; i++) { const x = (i & 1) * 2 - 1, z = 3 + i * 3.7; expect(Math.abs(power(a, x, z + (i === 6 ? s : 0)) - power(b, x, z + (i === 6 ? s + 0.5 : 0)))).toBeLessThan(30 * 42 * 0.12); } }
  });
  it('leave room for small lights right beside the player', () => {
    const got = list(true, l => { for (let i = 0; i < 12; i++) head(l, 3, 30 + i * 3); l.add([1, 0.5, 1], [0.5, 0.3, 1], 0.4, 6); head(l, 0, 0, true); }); expect(got.some(g => g.x === 1 && g.red > 5)).toBe(true);
  });
});
