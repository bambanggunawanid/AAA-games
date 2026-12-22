import { describe, expect, it } from 'vitest';
import type { Gltf } from '../../src/engine/files.ts';
import { quat, v3, type Quat, type V3 } from '../../src/engine/math.ts';
import { blend, forward, makePose, makeRig, makeWorld, posOf, reach, readClips, rotOf, sample, skinRows, turn } from '../../src/engine/skeleton.ts';

/** Hip, knee and ankle below a pelvis that stands on a turned root, with one clip that lifts the pelvis and turns the thigh. */
const s = Math.SQRT1_2, node = (name: string, parent: number, t: number[], r: number[] = [0, 0, 0, 1]) => ({ name, mesh: -1, skin: -1, parent, children: [], t, r, s: [1, 1, 1] });
const src = {
  nodes: [node('rig', -1, [0, 0, 0], [0, s, 0, s]), node('pelvis', 0, [0, 1, 0]), node('thigh_l', 1, [0.1, 0, 0]), node('calf_l', 2, [0, -0.45, 0.02]), node('foot_l', 3, [0, -0.42, -0.02])],
  meshes: [], materials: [], images: [], skins: [{ joints: [1, 2, 3, 4], inverseBind: new Float32Array(64) }],
  animations: [{ name: 'move', duration: 1, channels: [{ node: 1, path: 'translation', times: new Float32Array([0, 1]), values: new Float32Array([0, 1, 0, 0, 2, 0]), step: false }, { node: 2, path: 'rotation', times: new Float32Array([0, 1]), values: new Float32Array([0, 0, 0, 1, s, 0, 0, s]), step: false }] }],
} as unknown as Gltf;
const near = (a: ArrayLike<number>, b: ArrayLike<number>, e = 1e-4) => { expect(a.length).toBe(b.length); for (let i = 0; i < a.length; i++) expect(Math.abs(a[i] - b[i])).toBeLessThan(e); };

describe('skeleton', () => {
  const rig = makeRig(src);
  it('puts bones where parents and the node above the first bone say', () => { near(posOf({ p: rig.restP, q: rig.restQ }, 0), [0, 1, 0]); near(posOf({ p: rig.restP, q: rig.restQ }, 1), [0, 1, -0.1]); });
  it('samples clips, loops them and matches bones by name', () => {
    const c = readClips(src, rig).get('move')!, o = makePose(rig); sample(rig, c, 0.5, false, o); near(o.t.subarray(0, 3), [0, 1.5, 0]); sample(rig, c, 1.25, true, o); near(o.t.subarray(0, 3), [0, 1.25, 0]); expect(Math.hypot(...o.r.subarray(4, 8))).toBeCloseTo(1, 5);
  });
  it('blends the short way round', () => { const a = makePose(rig), b = makePose(rig); b.r.set([0, 0, 0, -1], 4); b.t[1] = 3; blend(a, b, 0.5); near(a.r.subarray(4, 8).map(Math.abs), [0, 0, 0, 1]); expect(a.t[1]).toBeCloseTo(2, 5); });
  it('reaches a target with bones of constant length and keeps the wanted end orientation', () => {
    for (const to of [[0.2, 0.35, 0.1], [-0.1, 0.5, -0.4], [0.05, 0.16, -0.1]] as V3[]) {
      const o = makePose(rig), w = makeWorld(rig); forward(rig, o, w); const aim: Quat = quat.norm([0.1, 0.3, 0, 1]); reach(rig, o, w, 1, 2, 3, to, aim); forward(rig, o, w);
      expect(v3.len(v3.sub(posOf(w, 3), to))).toBeLessThan(2e-3); expect(v3.len(v3.sub(posOf(w, 2), posOf(w, 1)))).toBeCloseTo(Math.hypot(0.45, 0.02), 4); const q = rotOf(w, 3); expect(Math.abs(q[0] * aim[0] + q[1] * aim[1] + q[2] * aim[2] + q[3] * aim[3])).toBeCloseTo(1, 4);
    }
  });
  it('stretches towards a target out of reach without breaking', () => { const o = makePose(rig), w = makeWorld(rig); forward(rig, o, w); reach(rig, o, w, 1, 2, 3, [0, -9, 0]); forward(rig, o, w); const p = posOf(w, 3); expect(p.every(Number.isFinite)).toBe(true); expect(v3.len(v3.sub(p, posOf(w, 1)))).toBeGreaterThan(0.86); });
  it('turns a bone in model space', () => { const o = makePose(rig), w = makeWorld(rig); forward(rig, o, w); const d = quat.axis([0, 0, 1], 0.4); const want = quat.mul(d, rotOf(w, 1)); turn(rig, o, w, 1, d); forward(rig, o, w); near(rotOf(w, 1), want); });
  it('writes finite skinning rows', () => { const w = makeWorld(rig), rows = new Float32Array(4 * 12); forward(rig, makePose(rig), w); skinRows(rig, w, new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 6, 7, 1]), rows); expect(rows.every(Number.isFinite)).toBe(true); });
});
