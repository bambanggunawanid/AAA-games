import { describe, expect, it } from 'vitest';
import type { Gltf } from '../../src/engine/files.ts';
import { quat, v3, type Quat, type V3 } from '../../src/engine/math.ts';
import { below, blend, forward, makePose, makeRig, makeWorld, overlay, posOf, reach, readClips, rotOf, sample, skinRows, turn, upper } from '../../src/engine/skeleton.ts';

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
  it('reads one clip alone and keeps one key of what stands still, none of the rest pose', () => {
    const times = new Float32Array([0, 0.5, 1]), still = [0.1, 0.2, 0.3, Math.sqrt(1 - 0.14)], ch = (n: number, path: string, v: number[]) => ({ node: n, path, times, values: new Float32Array([...v, ...v, ...v]), step: false });
    const two = { ...src, animations: [...src.animations, { name: 'hold', duration: 1, channels: [ch(1, 'translation', [0, 1, 0]), ch(2, 'rotation', still), ch(3, 'rotation', [0, 0, 0, -1])] }] } as unknown as Gltf, all = readClips(two, rig, rig, 'hold'), c = all.get('hold')!, o = makePose(rig); expect([...all.keys()]).toEqual(['hold']);
    expect(c.t).toHaveLength(0); expect(c.r).toHaveLength(1); expect(c.r[0].times).toHaveLength(1); for (const t of [0, 0.3, 1, 7]) { sample(rig, c, t, true, o); near(o.r.subarray(4, 8), still); near(o.t, rig.t0); }
  });
  it('lays the upper body of one pose over another and lets it face where it faced', () => {
    const names = ['pelvis', 'spine_01', 'spine_02', 'arm', 'leg'], body = makeRig({ ...src, nodes: names.map((n, i) => node(n, i === 4 ? 0 : i - 1, [0, i === 4 ? -0.4 : 0.2, 0])), skins: [{ joints: [0, 1, 2, 3, 4], inverseBind: new Float32Array(80) }], animations: [] } as unknown as Gltf), u = upper(body, 2, 1), a = makePose(body), b = makePose(body), w = makeWorld(body), by = quat.axis([0, 1, 0], 0.3); expect(below(body, 2)).toEqual([2, 3]);
    a.r.set(quat.axis([0, 1, 0], 1.2), 0); b.r.set(quat.axis([1, 0, 0], 0.5), 8); b.r.set(quat.axis([0, 0, 1], 0.7), 12); const legs = a.r.slice(0, 4); forward(body, b, w); const want = quat.mul(by, rotOf(w, 2)); overlay(body, u, a, b, 1, by, w); near(a.r.subarray(0, 4), legs); near(a.r.subarray(12, 16), b.r.subarray(12, 16)); forward(body, a, w); const q = rotOf(w, 2); expect(Math.abs(q[0] * want[0] + q[1] * want[1] + q[2] * want[2] + q[3] * want[3])).toBeCloseTo(1, 4);
    expect(Math.abs(a.r[5])).toBeGreaterThan(0.05);                                    // the back bends along
    const half = makePose(body), v = makeWorld(body); forward(body, b, v); overlay(body, u, half, b, 0, by, v); near(half.r, body.r0);
  });
});
