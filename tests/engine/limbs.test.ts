import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { beforeAll, describe, expect, it } from 'vitest';
import type { Shared } from '../../src/engine/engine.ts';
import { parseGltf, type Files, type Gltf } from '../../src/engine/files.ts';
import { quat, rng, type V3 } from '../../src/engine/math.ts';
import { createRiders, type RiderView } from '../../src/engine/riders.ts';
import { makeBody, makeRig, type Body, type Rig } from '../../src/engine/skeleton.ts';

/** Riders as the game draws them, read back from the matrices that go to the graphics card and checked against the sizes of the drawn mesh. */
const models = join(import.meta.dirname, '../../public/assets/models'), names = ['rider_a', 'rider_b', 'rider_anim', 'board'];
const files = { bytes: async (p: string) => { const b = readFileSync(join(models, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); } } as unknown as Files;
type State = Record<string, unknown>;
const lerp = (a: V3, b: V3, t: number): V3 => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
/** Nearest distance of two segments by trying many points of the first, so that it shares nothing with the code it checks. */
function apart(a: V3, b: V3, c: V3, d: V3): [number, number, number] {
  let best: [number, number, number] = [9, 0, 0]; const v = [d[0] - c[0], d[1] - c[1], d[2] - c[2]], l = v[0] ** 2 + v[1] ** 2 + v[2] ** 2 + 1e-9;
  for (let i = 0; i <= 12; i++) { const p = lerp(a, b, i / 12), t = Math.min(1, Math.max(0, ((p[0] - c[0]) * v[0] + (p[1] - c[1]) * v[1] + (p[2] - c[2]) * v[2]) / l)), e = Math.hypot(p[0] - c[0] - v[0] * t, p[1] - c[1] - v[1] * t, p[2] - c[2] - v[2] * t); if (e < best[0]) best = [e, i / 12, t]; } return best;
}

describe.skipIf(!names.every(n => existsSync(join(models, `${n}.glb`))))('hands and legs know the body', () => {
  let gltf: Map<string, Gltf>, rigs: Rig[], bodies: Body[];
  beforeAll(async () => { gltf = new Map(); for (const n of names) gltf.set(n, await parseGltf(files, `${n}.glb`)); rigs = [makeRig(gltf.get('rider_a')!), makeRig(gltf.get('rider_b')!)]; bodies = rigs.map((r, i) => makeBody(gltf.get(i ? 'rider_b' : 'rider_a')!, r)); });

  const stage = () => {
    let joints: Float32Array = new Float32Array(0); const random = Math.random; Math.random = rng(3);
    const riders = createRiders({ lib: { gltf, models: new Map() }, scene: { addSkinned: (o: { joints: Float32Array }) => { joints = o.joints; }, add() { } } } as unknown as Shared)!;
    const draw = (who: number, s: State, dt: number, time: number, fresh: boolean, eye: V3 = [0, 1, 3]) => { if (fresh) riders.jump('p'); riders.draw([{ id: 'p', look: { who }, state: { x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: s.speed, yaw: 0, s: 0, crouch: 0, lean: 0, slide: 0, board: 0, flags: 0, ...s }, up: [0, 1, 0] } as unknown as RiderView], dt, time, eye, () => 0); return joints; };
    return { riders, draw, done() { Math.random = random; } };
  };
  const point = (m: Float32Array, j: number, p: V3): V3 => [0, 4, 8].map(r => m[j * 12 + r] * p[0] + m[j * 12 + r + 1] * p[1] + m[j * 12 + r + 2] * p[2] + m[j * 12 + r + 3]) as V3;
  const bone = (who: number, m: Float32Array, n: string): V3 => { const r = rigs[who], j = r.at.get(n)!; return point(m, j, [r.restP[j * 3], r.restP[j * 3 + 1], r.restP[j * 3 + 2]]); };
  /** How deep arms are in trunk, helmet and legs or in each other, and thighs in the chest. */
  const depths = (who: number, m: Float32Array) => {
    const b = bodies[who], r = rigs[who], end: V3[] = []; for (let k = 0; k < 18; k++) { const j = b.bone[k], v = quat.rot(r.restQ.subarray(j * 4, j * 4 + 4), [b.at[k * 3], b.at[k * 3 + 1], b.at[k * 3 + 2]]); end.push(point(m, j, [r.restP[j * 3] + v[0], r.restP[j * 3 + 1] + v[1], r.restP[j * 3 + 2] + v[2]])); }
    let arm = 0, knee = 0; const sides = ['l', 'r'].map(s => { const E = bone(who, m, `lowerarm_${s}`), W = bone(who, m, `hand_${s}`), F = lerp(bone(who, m, `middle_01_${s}`), bone(who, m, `middle_03_${s}`), 0.5); return [[E, W, ...b.fore], [W, F, b.hand, b.hand * 0.9]] as [V3, V3, number, number][]; });
    for (const side of sides) for (const [p, q, r0, r1] of side) for (let c = 0; c < 9; c++) { const [d, s, t] = apart(p, q, end[c * 2], end[c * 2 + 1]); arm = Math.max(arm, r0 + (r1 - r0) * s + b.r[c * 2] + (b.r[c * 2 + 1] - b.r[c * 2]) * t - d); }
    for (const [p, q, r0, r1] of sides[0]) for (const [c, d, q0, q1] of sides[1]) { const [e, s, t] = apart(p, q, c, d); arm = Math.max(arm, r0 + (r1 - r0) * s + q0 + (q1 - q0) * t - e); }
    for (let k = 0; k < 2; k++) for (let c = 2; c < 4; c++) { const h = end[10 + k * 2], K = end[11 + k * 2], [d, , t] = apart(lerp(h, K, 0.6), K, end[c * 2], end[c * 2 + 1]); knee = Math.max(knee, b.r[11 + k * 2] + b.r[c * 2] + (b.r[c * 2 + 1] - b.r[c * 2]) * t - d); }
    return { arm, knee };
  };
  /** Anything a ride can ask for, mixed. */
  const any = (r: () => number): State => { const m = r() * 9 | 0, s: State = { speed: 1 + r() * 24, crouch: r() < 0.4 ? 0 : r() < 0.5 ? 1 : r(), lean: r() * 2 - 1, bump: r() < 0.3 ? r() : 0 }; if (m < 3) Object.assign(s, { slide: 0.3 + r() * 0.7, board: (r() < 0.5 ? -1 : 1) * (0.2 + r() * 1.2), flags: m ? 0 : 8 }); if (m === 3) Object.assign(s, { flags: 1, push: r() }); if (m === 4) s.flags = 4; if (m === 5) Object.assign(s, { flags: 32, brake: r() }); if (m === 6) Object.assign(s, { flags: 16, speed: 3 }); if (m === 7) s.speed = 0.1; return s; };

  it('takes its sizes from the mesh', () => { for (const b of bodies) { expect(b.r.every(r => r > 0.05 && r < 0.18)).toBe(true); expect(b.fore[0]).toBeGreaterThan(b.fore[1]); expect(b.hand).toBeGreaterThan(0.03); expect(b.hand).toBeLessThan(0.07); } expect(bodies[0].r[4]).toBeGreaterThan(bodies[1].r[4]); });
  it('keeps hands and forearms outside in every blend, for both bodies', () => {
    const st = stage(), r = rng(21); let worst = 0, over = 0, knees = 0; const n = 1200;
    for (let i = 0; i < n; i++) { const who = i & 1, s = any(r), d = depths(who, st.draw(who, s, 1 / 60, r() * 4, true)); worst = Math.max(worst, d.arm); if (d.arm > 0.01) over++; if (d.knee > 0.06) knees++; } st.done();
    // without the correction: 15 cm, about four states in ten, one in three. Knees may press the loose shirt flat, 4.5 cm
    expect(worst).toBeLessThan(0.07); expect(over / n).toBeLessThan(0.02); expect(knees / n).toBeLessThan(0.12);
  });
  it('leaves the feet on the deck', () => {
    const st = stage(), r = rng(5); for (let i = 0; i < 200; i++) { const s = { speed: 12, crouch: 1, slide: r(), board: r() < 0.5 ? -1 : 1, lean: 0 }, near = st.draw(i & 1, s, 1 / 60, 1, true).slice(), a = ['foot_l', 'foot_r'].map(f => bone(i & 1, near, f)), far = st.draw(i & 1, s, 0, 1, true, [0, 0, 99]), b = ['foot_l', 'foot_r'].map(f => bone(i & 1, far, f)); a.forEach((p, k) => expect(Math.hypot(p[0] - b[k][0], p[1] - b[k][1], p[2] - b[k][2])).toBeLessThan(0.015)); } st.done();
  });
  for (const hz of [60, 30]) it(`moves without jumps and stays outside while states change at ${hz} pictures a second`, () => {
    for (const who of [0, 1]) {
      const st = stage(), r = rng(77), was: V3[] = []; let s = any(r), left = 0, fast = 0, deep = 0, board = 0; const n = hz * 40, parts = ['hand_l', 'hand_r', 'calf_l', 'calf_r', 'head'];
      for (let i = 0; i < n; i++) {
        if ((left -= 1 / hz) < 0) { left = 0.3 + r() * 0.8; s = any(r); s.bump = 0; } board += ((s.board as number ?? 0) - board) * (1 - Math.exp(-10 / hz)); const m = st.draw(who, { ...s, push: undefined, board }, 1 / hz, i / hz, i === 0), hip = bone(who, m, 'pelvis'), c = Math.cos(board), q = Math.sin(board);
        parts.forEach((p, k) => { const v = bone(who, m, p), x = v[0] - hip[0], z = v[2] - hip[2], now: V3 = [x * c - z * q, v[1] - hip[1], x * q + z * c]; if (i) fast = Math.max(fast, Math.hypot(now[0] - was[k][0], now[1] - was[k][1], now[2] - was[k][2]) * hz); was[k] = now; }); if (depths(who, m).arm > 0.03) deep++;
      }
      st.done(); expect(fast).toBeLessThan(30); expect(deep / n).toBeLessThan(0.04);   // plain blending: hands at up to 57 m/s, inside in one picture of four
    }
  });
  it('costs little', () => { const st = stage(), r = rng(9), S = Array.from({ length: 20 }, () => any(r)); let best = 1e9; for (let b = 0; b < 12; b++) { const t = performance.now(); for (let i = 0; i < 400; i++) st.draw(0, S[(i / 20) | 0], 1 / 60, i / 60, false); best = Math.min(best, (performance.now() - t) / 400); } st.done(); expect(best).toBeLessThan(0.6); });
});
