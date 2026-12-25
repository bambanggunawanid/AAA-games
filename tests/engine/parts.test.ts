import { beforeAll, describe, expect, it } from 'vitest';
import { m4, quat, rng, v3, type Quat, type V3 } from '../../src/engine/math.ts';
import { makeWorld, posOf, rotOf } from '../../src/engine/skeleton.ts';
import { DECKS, PARENT, PART, PARTS, newPose } from '../../src/game/body.ts';
import { createFall } from '../../src/game/fall.ts';
import { boxShapes } from '../../src/game/shapes.ts';
import { evenPlace, people, ready, riding, skinned, type Person } from '../game/falls.ts';

/** From the drawn bones to the parts of a falling body and back, on every rig there is. */
describe.skipIf(!ready)('bones and parts', () => {
  let crowd: Person[]; beforeAll(async () => { crowd = await people(); }, 60000);
  const clips = ['cruise', 'tuck', 'slide_heel', 'slide_toe', 'carve_toe', 'airbrake', 'push', 'cheer', 'shove_l', 'sk_stride', 'hv_tuck'];

  it('bones to parts and back are the same bones, in every clip and on every rig', () => {
    const r = rng(3); for (const p of crowd) for (const clip of clips) {
      expect(p.clips.has(clip), clip).toBe(true);
      const a = riding(p, clip, r(), 300 * r(), 50 * r(), -200 * r(), 6 * r(), r() - 0.5, 0.2 * r()), { at } = p.link.start(a.world, a.root, a.board), w = makeWorld(p.rig), o: V3 = [at.p[0], at.p[1], at.p[2]], root = quat.fromMat(a.root);
      p.link.bones(at, o, w);
      for (let j = 0; j < p.rig.n; j++) {
        const want = v3.sub(m4.point(a.root, posOf(a.world, j)), o), q = quat.mul(root, rotOf(a.world, j)), g = rotOf(w, j); expect(v3.len(v3.sub(want, posOf(w, j))), `${p.name} ${clip} ${p.rig.names[j]}`).toBeLessThan(2e-4);
        expect(Math.abs(q[0] * g[0] + q[1] * g[1] + q[2] * g[2] + q[3] * g[3]), `${p.name} ${clip} ${p.rig.names[j]}`).toBeGreaterThan(0.99999);
      }
      const back = p.link.board(at, o, m4.make()); for (let i = 0; i < 12; i++) expect(back[i]).toBeCloseTo(a.board[i], 4); for (let i = 0; i < 3; i++) expect(back[12 + i] + o[i]).toBeCloseTo(a.board[12 + i], 3);
    }
  });
  it('the first step of a fall draws what was drawn before', () => {
    for (const p of crowd) {
      const a = riding(p, 'tuck', 0.4, 0, 0.3, 0, 0.7, 0.2), s = p.link.start(a.world, a.root, a.board), F = createFall(p.plan, DECKS.board, evenPlace({ grade: 0 }), boxShapes()), w = makeWorld(p.rig);
      F.start({ ...s, ms: 0, v: [3, 0, 12] }); p.link.bones(F.pose(1, newPose()), [0, 0, 0], w);
      for (let j = 0; j < p.rig.n; j++) expect(v3.len(v3.sub(m4.point(a.root, posOf(a.world, j)), posOf(w, j))), `${p.name} ${p.rig.names[j]}`).toBeLessThan(3e-3);
    }
  });
  it('a part takes its bones along; back and neck bend as a curve', () => {
    const p = crowd[0], a = riding(p, 'cruise', 0.3, 0, 0, 0, 0), { at } = p.link.start(a.world, a.root), w0 = makeWorld(p.rig), w = makeWorld(p.rig), j = (n: string) => p.rig.at.get(n)!; p.link.bones(at, [0, 0, 0], w0);
    // the forearm turns by 40 degrees about the elbow
    const o = { p: at.p.slice(), q: at.q.slice() }, i = PART.fore_l, t = quat.axis([0, 0, 1], 0.7), q = quat.mul(t, [o.q[i * 4], o.q[i * 4 + 1], o.q[i * 4 + 2], o.q[i * 4 + 3]] as Quat); o.q.set(q, i * 4);
    p.link.bones(o, [0, 0, 0], w); expect(v3.len(v3.sub(posOf(w, j('lowerarm_l')), posOf(w0, j('lowerarm_l'))))).toBeLessThan(1e-4); expect(v3.len(v3.sub(posOf(w, j('upperarm_l')), posOf(w0, j('upperarm_l'))))).toBeLessThan(1e-5);
    const elbow = posOf(w0, j('lowerarm_l')), want = v3.add(elbow, quat.rot(t, v3.sub(posOf(w0, j('hand_l')), elbow))); expect(v3.len(v3.sub(posOf(w, j('hand_l')), want))).toBeLessThan(1e-3);
    // the chest turns by 30 degrees about the waist: every bone of the spine a little
    const c = { p: at.p.slice(), q: at.q.slice() }, s = quat.axis([0, 1, 0], 0.52);
    for (let k = 1; k < 7; k++) {
      const was: V3 = [c.p[k * 3], c.p[k * 3 + 1], c.p[k * 3 + 2]], waist: V3 = [at.p[3], at.p[4], at.p[5]]; c.p.set(v3.add(waist, quat.rot(s, v3.sub(was, waist))), k * 3);
      c.q.set(quat.mul(s, [c.q[k * 4], c.q[k * 4 + 1], c.q[k * 4 + 2], c.q[k * 4 + 3]] as Quat), k * 4);
    }
    p.link.bones(c, [0, 0, 0], w);
    const turned = (n: string) => { const x = rotOf(w0, j(n)), y = rotOf(w, j(n)); return 2 * Math.acos(Math.min(1, Math.abs(x[0] * y[0] + x[1] * y[1] + x[2] * y[2] + x[3] * y[3]))); }; expect(turned('pelvis')).toBeLessThan(0.01);
    expect(turned('spine_01')).toBeGreaterThan(0.05); expect(turned('spine_02')).toBeGreaterThan(turned('spine_01') + 0.1); expect(turned('spine_03')).toBeCloseTo(0.52, 2); expect(turned('hand_r')).toBeCloseTo(0.52, 2);
  });
  it('the balls follow the drawn mesh: hardly any skin stands out, both sides alike', () => {
    for (const p of crowd) {
      const { plan } = p, a = riding(p, 'cruise', 0.3, 0, 0, 0, 0), { balls } = p.link.start(a.world, a.root), at = (i: number): V3 => [balls[i * 3], balls[i * 3 + 1], balls[i * 3 + 2]], w = makeWorld(p.rig), r = quat.fromMat(a.root);
      for (let j = 0; j < p.rig.n; j++) { w.p.set(m4.point(a.root, posOf(a.world, j)), j * 3); w.q.set(quat.mul(r, rotOf(a.world, j)), j * 4); }
      const off: number[] = [];
      for (const V of skinned(p, w, [0, 0, 0])) for (let n = 0; n < V.length; n += 21) {
        let d = 9;
        for (const [x, y] of plan.rods) {
          const A = at(x), B = at(y), u = v3.sub(B, A), v = v3.sub([V[n], V[n + 1], V[n + 2]], A), t = Math.max(0, Math.min(1, v3.dot(u, v) / (v3.dot(u, u) + 1e-9)));
          d = Math.min(d, v3.len(v3.sub(v, v3.mul(u, t))) - plan.balls[x].r - (plan.balls[y].r - plan.balls[x].r) * t);
        }
        off.push(d);
      }
      off.sort((x, y) => x - y); expect(off[Math.floor(off.length * 0.95)], p.name).toBeLessThan(0.035); expect(off[off.length >> 1], `${p.name} is not wrapped in air`).toBeGreaterThan(-0.02);
      expect(plan.balls.length).toBeGreaterThan(40); expect(plan.joint.length).toBe(PARTS);
      for (const [l, q] of [[3, 5], [4, 6], [7, 10], [8, 11], [9, 12]]) {
        const len = (i: number) => v3.len(v3.sub(plan.end[i] as V3, plan.joint[i] as V3)); expect(Math.abs(len(l) - len(q)), p.name).toBeLessThan(0.02); expect(PARENT[l]).toBe(l === 3 ? 1 : l === 7 ? 0 : l - 1);
      }
    }
  });
  it('wheel shoes get rollers under the soles', async () => {
    const [p] = await people(['rider_b'], 0.095), [q] = crowd.filter(c => c.name === 'rider_b'); expect(p.plan.balls.length).toBe(q.plan.balls.length + 4);
    const low = (c: Person) => Math.min(...c.plan.balls.map(b => b.at[1] - b.r)); expect(low(q) - low(p)).toBeCloseTo(0.095, 2);
  }, 60000);
});
