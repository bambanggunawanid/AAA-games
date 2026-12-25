/** Between bones and the parts of a falling body (src/game/body.ts).
 *
 *    const plan = planOf(gltf, rig, shoes ? 0.095 : 0);              // once for each character, plain data for the game; with wheel shoes it is another plan
 *    const link = createLink(rig, plan);                             // once for each rider drawn
 *    const start = link.start(world, root, board);                   // the bones as they are drawn right now, `root` puts the model into the world, `board` is the matrix of the board
 *    fall.start({ ...start, ms, v });                                // the body begins in exactly this pose
 *    link.bones(fall.pose(f, pose), origin, world);                  // later, every frame: bones again, relative to `origin`; draw them with a root that only moves by it
 *    link.board(pose, origin, matrix);                               // and the board
 *
 *  A bone keeps its place on its part as it was when the fall began. Bones between two parts (spine, neck) share the turn, so the back bends as a curve.
 *  link.start() has to be called for every fall anew, by whoever draws him: it is what remembers those places. If the game started the fall in another pose than the drawn one, call it with the
 *  drawn bones all the same; the difference shows as a jump in the first frame, nothing else. */
import { PARTS, type Measures, type P3, type Plan, type Pose, makePlan, newPose } from '../game/body.ts';
import type { Gltf } from './files.ts';
import { type Mat4, type Quat, type V3, m4, quat, v3 } from './math.ts';
import { type Rig, type World, posOf, rotOf } from './skeleton.ts';

/** The bone that carries each part. */
const MAIN = ['pelvis', 'spine_03', 'head', 'upperarm_l', 'lowerarm_l', 'upperarm_r', 'lowerarm_r', 'thigh_l', 'calf_l', 'foot_l', 'thigh_r', 'calf_r', 'foot_r'];
/** Bones that belong to two parts: lower one, upper one, and the share of the upper one. */
const SHARED: Record<string, readonly [number, number, number]> = { spine_01: [0, 1, 0.22], spine_02: [0, 1, 0.6], neck_01: [1, 2, 0.45] };

/** Bones of a braid from the head down, if there is one. */
const braidOf = (rig: Rig): number[] => rig.names.flatMap((n, j) => (/^hair_\d+$/.test(n) ? [j] : [])).sort((a, b) => (rig.names[a] < rig.names[b] ? -1 : 1)), clampR = (r: number) => Math.min(0.05, Math.max(0.01, r));
const rank = (a: number[], f: number, none: number) => (a.length > 5 ? a.sort((x, y) => x - y)[Math.round((a.length - 1) * f)] : none);

/** Measures a character: joints from the rig, thickness slice by slice from the drawn mesh, loose clothes and helmet included. `skates`: height of the wheel frames below the soles, 0 = none. */
export function planOf(src: Gltf, rig: Rig, skates = 0): Plan {
  const at = (n: string) => rig.at.get(n) ?? 0, pos = (n: string) => posOf({ p: rig.restP, q: rig.restQ }, at(n)), has = (n: string) => rig.at.has(n), near = new Map<string, V3[]>(), sides = <T>(f: (s: string) => T): T[] => ['l', 'r'].map(f);
  const node = src.nodes.find(n => n.skin >= 0 && n.mesh >= 0 && n.name.endsWith('LOD1')) ?? src.nodes.find(n => n.skin >= 0 && n.mesh >= 0);
  for (const p of src.meshes[node?.mesh ?? 0]?.prims ?? []) {
    const P = p.attrs.POSITION, J = p.attrs.JOINTS_0, W = p.attrs.WEIGHTS_0; if (!P || !J || !W) continue;
    for (let i = 0; i < P.count; i++) {
      let k = 0; for (let c = 1; c < 4; c++) if (W.data[i * 4 + c] > W.data[i * 4 + k]) k = c; const n = rig.names[J.data[i * 4 + k]]; let l = near.get(n); if (!l) near.set(n, l = []); l.push([P.data[i * 3], P.data[i * 3 + 1], P.data[i * 3 + 2]]);
    }
  }
  const of = (...n: string[]) => n.flatMap(x => near.get(x) ?? []), neck0 = pos('neck_01'), head0 = pos('head'), waist0 = pos('spine_03'), pelvis = pos('pelvis');
  /** A slice of `pts` at c, square to the axis: its middle and its half extents forward and sideways. */
  const slice = (pts: V3[], c: V3, axis: V3, half: number, none: number) => {
    const u = v3.norm(axis), e = v3.norm(v3.cross([1, 0, 0], u)), s = v3.cross(u, e), xs: number[] = [], es: number[] = [];
    for (const p of pts) { const q = v3.sub(p, c); if (Math.abs(v3.dot(q, u)) < half) { xs.push(v3.dot(q, s)); es.push(v3.dot(q, e)); } }
    const x0 = rank(xs, 0.02, -none), x1 = rank(xs, 0.98, none), e0 = rank(es, 0.02, -none), e1 = rank(es, 0.98, none); return { p: v3.mad(v3.mad(c, e, (e0 + e1) / 2), s, (x0 + x1) / 2), deep: (e1 - e0) / 2, wide: (x1 - x0) / 2 };
  };
  const trunk = of('pelvis', 'spine_01', 'spine_02', 'spine_03', 'clavicle_l', 'clavicle_r'), cut = (c: V3, axis: V3) => {
    const s = slice(trunk, c, axis, 0.05, 0.14), r = Math.max(0.07, Math.min(s.deep, s.wide)); return { p: [0, s.p[1], s.p[2]] as V3, r, w: Math.min(r, Math.max(0.005, s.wide - r)) };
  };
  /** Round slices down a limb from a to b, as thick as what hangs on these bones there; never thicker than `most`. */
  const down = (a: V3, b: V3, ts: number[], bones: string[], none: number, most: number) => {
    const pts = of(...bones), half = v3.len(v3.sub(b, a)) * 0.14; return ts.map(t => { const s = slice(pts, v3.mix(a, b, t), v3.sub(b, a), half, none), r = Math.min(most, (s.deep + s.wide) / 2); return { p: s.p, r }; });
  };
  const box = [0, 1, 2].map(i => {
    const v = of('head').map(p => p[i]); return v.length > 5 ? [rank(v, 0.01, 0), rank(v, 0.99, 0)] : [head0[i] + (i === 1 ? 0 : -0.1), head0[i] + (i === 1 ? 0.22 : 0.1)];
  }), size = box.map(b => (b[1] - b[0]) / 2), mid = box.map(b => (b[0] + b[1]) / 2) as V3;
  const r = Math.min(size[0] * 1.04, size[1]), tall = Math.max(0, size[1] - r), deep = Math.max(0, size[2] - r), joint = (n: string) => sides(s => pos(`${n}_${s}`)), S = joint('upperarm'), E = joint('lowerarm'),
    W = joint('hand'), H = joint('thigh'), K = joint('calf'), A = joint('foot');
  const finger = (s: string, i: number, n: string, k: number) => (has(`${n}_${s}`) ? pos(`${n}_${s}`) : v3.mad(W[i], v3.norm(v3.sub(W[i], E[i])), k)),
    palm = (s: string, i: number) => slice(of(`hand_${s}`), v3.mix(W[i], finger(s, i, 'middle_01', 0.09), 0.6), v3.sub(finger(s, i, 'middle_01', 0.09), W[i]), 0.05, 0.03).deep;
  /** What sticks out farthest at the end of a finger, and how thick it is there. */
  const end = (s: string, n: string): { p: V3; r: number; on: string } => {
    const on = `${n}_03_${s}`, a = pos(on), l = of(on), d = v3.norm(v3.sub(a, pos(`${n}_02_${s}`))), far = Math.max(0.012, rank(l.map(p => v3.dot(v3.sub(p, a), d)), 0.98, 0.022)); return { p: v3.mad(a, d, far - 0.01), r: 0.012, on };
  };
  const m: Measures = {
    tail: braidOf(rig).map(j => rig.names[j]).flatMap((n, i, l) => {
      const a = pos(n), pts = of(n), r = clampR((rank(pts.map(p => p[0]), 0.98, 0.02) - rank(pts.map(p => p[0]), 0.02, -0.02)) / 2), d = i ? v3.norm(v3.sub(a, pos(l[i - 1]))) : [0, -1, 0] as V3;
      return i < l.length - 1 ? [{ p: a, r }] : [{ p: a, r }, { p: v3.mad(a, d, Math.max(0.04, rank(pts.map(p => v3.dot(v3.sub(p, a), d)), 0.98, 0.1))), r: r * 0.7 }];
    }),
    pelvis, waist: v3.mix(has('spine_01') ? pos('spine_01') : pelvis, waist0, 0.5), neck: v3.mix(neck0, head0, 0.5), crown: [0, box[1][1], mid[2]], shoulder: S, elbow: E, wrist: W, hip: H, knee: K, ankle: A,
      knuckle: sides(s => s).map((s, i) => finger(s, i, 'middle_01', 0.09)),
    trunk: [cut(pelvis, v3.sub(waist0, pelvis)), cut(waist0, v3.sub(neck0, pelvis)), cut(v3.mix(waist0, neck0, 0.5), v3.sub(neck0, waist0)), cut(v3.mix(waist0, neck0, 0.86), v3.sub(neck0, waist0))], throat: { p: v3.mix(neck0, head0, 0.4), r: 0.065 },
    head: [{ p: v3.add(mid, [0, -tall, deep]), r }, { p: v3.add(mid, [0, tall, 0]), r }, { p: v3.add(mid, [0, -tall * 0.3, -deep]), r }],
    upper: sides(s => s).map((s, i) => down(S[i], E[i], [0.08, 0.55], [`upperarm_${s}`], 0.055, 0.11)),
    fore: sides(s => s).map((s, i) => {
      const k = finger(s, i, 'middle_01', 0.09), h = Math.max(0.028, palm(s, i) * 1.15), t = has(`middle_03_${s}`) && has(`middle_02_${s}`) ? end(s, 'middle') : { p: finger(s, i, 'middle_03', 0.16), r: 0.02 };
      return [...down(E[i], W[i], [0.02, 0.5, 0.96], [`lowerarm_${s}`], 0.04, 0.1), { p: k, r: h }, { p: t.p, r: t.r }];
    }),
    fingers: sides(s => ['index', 'pinky', 'thumb'].filter(n => has(`${n}_03_${s}`) && has(`${n}_02_${s}`)).map(n => end(s, n))),
    thigh: sides(s => s).map((s, i) => down(H[i], K[i], [0.14, 0.46, 0.8], [`thigh_${s}`], 0.09, 0.16)), calf: sides(s => s).map((s, i) => down(K[i], A[i], [0.02, 0.33, 0.65, 0.94], [`calf_${s}`], 0.06, 0.13)),
    foot: sides(s => s).map((s, i) => {                          // from the sole up; what is strapped on is not part of the mesh
      const pts = of(`foot_${s}`, `ball_${s}`), F = pos(`ball_${s}`), f = v3.norm([F[0] - A[i][0], 0, F[2] - A[i][2]]), along = pts.map(p => v3.dot(v3.sub(p, A[i]), f)), low = rank(pts.map(p => p[1]), 0.02, 0),
        a = rank([...along], 0.01, -0.07), b = rank([...along], 0.99, 0.19);
      /** As thick as the shoe is within 9 cm of its end: half its width or half its height. */
      const thick = (end: number, least: number) => {
        const l = pts.filter((_, n) => Math.abs(along[n] - end) < 0.09), w = l.map(p => (p[0] - A[i][0]) * f[2] - (p[2] - A[i][2]) * f[0]);
        return Math.min(0.07, Math.max(least, Math.min((rank([...w], 0.97, least) - rank([...w], 0.03, -least)) / 2, (rank(l.map(p => p[1]), 0.97, low + 2 * least) - low) / 2)));
      }, h = thick(a, 0.045), t = thick(b, 0.04);
      return [{ p: v3.mad([A[i][0], low + h, A[i][2]], f, a + h), r: h }, { p: v3.mad([A[i][0], low + t, A[i][2]], f, b - t), r: t }]; }), skates,
  };
  return makePlan(m);
}

export interface Link {
  /** Reads the drawn bones: where every part and every ball of the plan is in the world, and the board by the matrix it is drawn with (without scale; its origin lies on the road between the wheels).
   *  Keep the result, or copy it: the next call writes over it. */
  start(w: World, root: Mat4, board?: Mat4): { at: Pose; balls: Float64Array };
  /** Bones from the parts, relative to `origin`. */
  bones(at: Pose, origin: P3, w: World): void;
  /** The matrix to draw the board with, relative to `origin`. */
  board(at: Pose, origin: P3, out: Mat4): Mat4;
}
export function createLink(rig: Rig, plan: Plan): Link {
  const main = MAIN.map(n => rig.at.get(n) ?? 0), braid = plan.tail?.length ? braidOf(rig) : [], at = newPose(), balls = new Float64Array(plan.balls.length * 3), rest: World = { p: rig.restP, q: rig.restQ };
  /** For every bone the part it hangs on, a second one it shares, and how much of that. */
  const of = rig.names.map((name, j) => {
    const s = SHARED[name]; if (s) return s;
    for (let a = j; a >= 0; a = rig.parent[a]) { const p = main.indexOf(a); if (p >= 0) return [p, p, 0] as const; const q = SHARED[rig.names[a]]; if (q) return [q[2] < 0.5 ? q[0] : q[1], 0, 0] as const; }
    return [0, 0, 0] as const;
  });
  const P = new Float64Array(rig.n * 6), R = new Float64Array(rig.n * 8), ride = plan.balls.map(b => rig.at.get(b.on) ?? main[b.part]),
    place = plan.balls.map((b, i) => quat.rot(quat.inv(rotOf(rest, ride[i])), v3.sub(b.at as V3, posOf(rest, ride[i]))));
  const partP = (p: Pose, i: number): V3 => [p.p[i * 3], p.p[i * 3 + 1], p.p[i * 3 + 2]], partQ = (p: Pose, i: number): Quat => [p.q[i * 4], p.q[i * 4 + 1], p.q[i * 4 + 2], p.q[i * 4 + 3]];
  return {
    start(w, root, board) {
      if (board) { at.p.set([board[12], board[13], board[14]], PARTS * 3); at.q.set(quat.fromMat(board), PARTS * 4); }
      const rq = quat.fromMat(root), bp = rig.names.map((_, j) => m4.point(root, posOf(w, j))), bq = rig.names.map((_, j) => quat.norm(quat.mul(rq, rotOf(w, j))));
      for (let i = 0; i < PARTS; i++) { const j = main[i], q = quat.norm(quat.mul(bq[j], quat.inv(rotOf(rest, j)))); at.q.set(q, i * 4); at.p.set(v3.add(bp[j], quat.rot(q, v3.sub(plan.joint[i] as V3, posOf(rest, j)))), i * 3); }
      for (let j = 0; j < rig.n; j++) for (const [k, p] of [of[j][0], of[j][1]].entries()) { const q = quat.inv(partQ(at, p)); P.set(quat.rot(q, v3.sub(bp[j], partP(at, p))), j * 6 + k * 3); R.set(quat.mul(q, bq[j]), j * 8 + k * 4); }
      plan.balls.forEach((_, i) => balls.set(v3.add(bp[ride[i]], quat.rot(bq[ride[i]], place[i])), i * 3));
      // the tip of a braid has no bone of its own
      if (braid.length) { at.tail ??= new Float64Array(plan.tail!.length * 3); braid.forEach((j, k) => { at.tail!.set(bp[j], k * 3); }); const j = braid[braid.length - 1], n = braid.length; at.tail.set(v3.add(bp[j], quat.rot(quat.mul(bq[j], quat.inv(rotOf(rest, j))), v3.sub(plan.tail![n].p as V3, posOf(rest, j)))), n * 3); }
      return { at, balls };
    },
    board: (o, origin, out) => m4.trs(out, v3.sub(partP(o, PARTS), origin as V3), partQ(o, PARTS), 1),
    bones(o, origin, w) {
      for (let j = 0; j < rig.n; j++) {
        const [a, b, f] = of[j], get = (p: number, k: number): [V3, Quat] => {
          const q = partQ(o, p), i = j * 6 + k * 3, l = j * 8 + k * 4; return [v3.add(v3.sub(partP(o, p), origin as V3), quat.rot(q, [P[i], P[i + 1], P[i + 2]])), quat.mul(q, [R[l], R[l + 1], R[l + 2], R[l + 3]])];
        }, [p, q] = get(a, 0);
        if (f > 0) { const [p1, q1] = get(b, 1); w.p.set(v3.mix(p, p1, f), j * 3); w.q.set(quat.nlerp(q, q1, f), j * 4); } else { w.p.set(p, j * 3); w.q.set(quat.norm(q), j * 4); }
      }
      // a braid points from one of its points to the next one
      const l = o.tail; if (l) braid.forEach((j, k) => {
        const a = v3.sub([l[k * 3], l[k * 3 + 1], l[k * 3 + 2]], origin as V3), b = v3.sub([l[k * 3 + 3], l[k * 3 + 4], l[k * 3 + 5]], origin as V3), q = rotOf(w, j), was = quat.rot(quat.mul(q, quat.inv(rotOf(rest, j))), v3.sub(plan.tail![k + 1].p as V3, plan.tail![k].p as V3));
        w.p.set(a, j * 3); w.q.set(quat.norm(quat.mul(quat.between(v3.norm(was), v3.norm(v3.sub(b, a))), q)), j * 4);
      });
    },
  };
}
