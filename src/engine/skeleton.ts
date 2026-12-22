/** Skeletons without a scene graph: sampled clips, blending, forward kinematics and two-bone reaches. Unit scale throughout. */
import type { Gltf } from './files.ts';
import { type Mat4, type Quat, type V3, clamp, m4, quat, v3 } from './math.ts';

export interface Rig {
  n: number; names: string[]; at: Map<string, number>; parent: Int16Array; order: number[];
  t0: Float32Array; r0: Float32Array;                  // rest pose, local
  inverse: Float32Array; baseP: V3; baseQ: Quat;       // what stands above the first bone
  restP: Float32Array; restQ: Float32Array;            // rest pose, model space
}
export interface Pose { t: Float32Array; r: Float32Array }
export interface World { p: Float32Array; q: Float32Array }
interface Track { j: number; times: Float32Array; v: Float32Array; step: boolean }
export interface Clip { name: string; duration: number; t: Track[]; r: Track[] }

export const makePose = (rig: Rig): Pose => ({ t: rig.t0.slice(), r: rig.r0.slice() });
export const makeWorld = (rig: Rig): World => ({ p: new Float32Array(rig.n * 3), q: new Float32Array(rig.n * 4) });

export function makeRig(src: Gltf): Rig {
  const skin = src.skins[0], n = skin.joints.length, index = new Map(skin.joints.map((k, i) => [k, i])), parent = new Int16Array(n), t0 = new Float32Array(n * 3), r0 = new Float32Array(n * 4), names: string[] = [];
  let baseP: V3 = [0, 0, 0], baseQ: Quat = [0, 0, 0, 1];
  skin.joints.forEach((k, i) => {
    const o = src.nodes[k]; names.push(o.name); t0.set(o.t, i * 3); r0.set(o.r, i * 4); parent[i] = index.get(o.parent) ?? -1;
    if (parent[i] < 0) { let p: V3 = [0, 0, 0], q: Quat = [0, 0, 0, 1]; for (let a = o.parent; a >= 0; a = src.nodes[a].parent) { const m = src.nodes[a]; p = v3.add(m.t as V3, quat.rot(m.r, p)); q = quat.mul(m.r, q); } baseP = p; baseQ = q; }
  });
  const order: number[] = [], done = new Set<number>([-1]); while (order.length < n) for (let i = 0; i < n; i++) if (!done.has(i) && done.has(parent[i])) { done.add(i); order.push(i); }
  const rig: Rig = { n, names, at: new Map(names.map((x, i) => [x, i])), parent, order, t0, r0, inverse: skin.inverseBind, baseP, baseQ, restP: new Float32Array(n * 3), restQ: new Float32Array(n * 4) };
  forward(rig, { t: t0, r: r0 }, { p: rig.restP, q: rig.restQ }); return rig;
}

/** Clips by name. Bones are matched by name, so the clips of one rider also drive another. */
export function readClips(src: Gltf, rig: Rig, own = makeRig(src)): Map<string, Clip> {
  const out = new Map<string, Clip>(), leg = (r: Rig) => Math.abs(r.restP[(r.at.get('thigh_l') ?? 0) * 3 + 1] - r.restP[(r.at.get('foot_l') ?? 0) * 3 + 1]) || 1, k = leg(rig) / leg(own);
  for (const a of src.animations) {
    const c: Clip = { name: a.name, duration: a.duration, t: [], r: [] };
    for (const ch of a.channels) {
      const name = src.nodes[ch.node].name, j = rig.at.get(name), from = own.at.get(name); if (j === undefined || from === undefined || ch.path === 'scale') continue;
      if (ch.path === 'rotation') c.r.push({ j, times: ch.times, v: ch.values, step: ch.step });
      else { const v = new Float32Array(ch.values.length); for (let i = 0; i < v.length; i++) v[i] = rig.t0[j * 3 + i % 3] + (ch.values[i] - own.t0[from * 3 + i % 3]) * k; c.t.push({ j, times: ch.times, v, step: ch.step }); }
    }
    out.set(a.name, c);
  }
  return out;
}

export function sample(rig: Rig, c: Clip, time: number, loop: boolean, o: Pose): void {
  o.t.set(rig.t0); o.r.set(rig.r0); const t = loop && c.duration > 0 ? ((time % c.duration) + c.duration) % c.duration : clamp(time, 0, c.duration);
  const seek = (k: Track) => { const T = k.times; let lo = 0, hi = T.length - 1; if (hi <= 0 || t <= T[0]) return [0, 0, 0]; if (t >= T[hi]) return [hi, hi, 0]; while (hi - lo > 1) { const m = (lo + hi) >> 1; if (T[m] <= t) lo = m; else hi = m; } return [lo, hi, k.step ? 0 : (t - T[lo]) / (T[hi] - T[lo])]; };
  for (const k of c.t) { const [a, b, f] = seek(k); for (let i = 0; i < 3; i++) o.t[k.j * 3 + i] = k.v[a * 3 + i] * (1 - f) + k.v[b * 3 + i] * f; }
  for (const k of c.r) { const [a, b, f] = seek(k); mixQuat(o.r, k.j * 4, k.v, a * 4, k.v, b * 4, f); }
}
function mixQuat(o: Float32Array, oi: number, a: ArrayLike<number>, ai: number, b: ArrayLike<number>, bi: number, f: number) {
  const s = a[ai] * b[bi] + a[ai + 1] * b[bi + 1] + a[ai + 2] * b[bi + 2] + a[ai + 3] * b[bi + 3] < 0 ? -f : f, g = 1 - f, x = a[ai] * g + b[bi] * s, y = a[ai + 1] * g + b[bi + 1] * s, z = a[ai + 2] * g + b[bi + 2] * s, w = a[ai + 3] * g + b[bi + 3] * s, l = 1 / (Math.sqrt(x * x + y * y + z * z + w * w) || 1);
  o[oi] = x * l; o[oi + 1] = y * l; o[oi + 2] = z * l; o[oi + 3] = w * l;
}
/** a moves towards b by f; `mask` can hold single bones back. */
export function blend(a: Pose, b: Pose, f: number, mask?: Float32Array): void {
  if (f <= 0.0005) return; const n = a.r.length / 4;
  for (let j = 0; j < n; j++) { const k = mask ? f * mask[j] : f; if (k <= 0) continue; for (let i = 0; i < 3; i++) a.t[j * 3 + i] += (b.t[j * 3 + i] - a.t[j * 3 + i]) * k; mixQuat(a.r, j * 4, a.r, j * 4, b.r, j * 4, k); }
}

/** Positions and orientations of all bones in model space. */
export function forward(rig: Rig, o: Pose, w: World): void {
  const { p, q } = w, { t, r } = o;
  for (const j of rig.order) {
    const a = rig.parent[j], P = a < 0 ? rig.baseP : p, pi = a < 0 ? 0 : a * 3, Q = a < 0 ? rig.baseQ : q, qi = a < 0 ? 0 : a * 4, x = Q[qi], y = Q[qi + 1], z = Q[qi + 2], s = Q[qi + 3], vx = t[j * 3], vy = t[j * 3 + 1], vz = t[j * 3 + 2];
    const cx = 2 * (y * vz - z * vy), cy = 2 * (z * vx - x * vz), cz = 2 * (x * vy - y * vx);
    p[j * 3] = P[pi] + vx + s * cx + y * cz - z * cy; p[j * 3 + 1] = P[pi + 1] + vy + s * cy + z * cx - x * cz; p[j * 3 + 2] = P[pi + 2] + vz + s * cz + x * cy - y * cx;
    const bx = r[j * 4], by = r[j * 4 + 1], bz = r[j * 4 + 2], bw = r[j * 4 + 3];
    q[j * 4] = s * bx + x * bw + y * bz - z * by; q[j * 4 + 1] = s * by - x * bz + y * bw + z * bx; q[j * 4 + 2] = s * bz + x * by - y * bx + z * bw; q[j * 4 + 3] = s * bw - x * bx - y * by - z * bz;
  }
}
export const posOf = (w: World, j: number): V3 => [w.p[j * 3], w.p[j * 3 + 1], w.p[j * 3 + 2]];
export const rotOf = (w: World, j: number): Quat => [w.q[j * 4], w.q[j * 4 + 1], w.q[j * 4 + 2], w.q[j * 4 + 3]];

/** Turns bone j by `d` in model space. Call `forward` afterwards. */
export function turn(rig: Rig, o: Pose, w: World, j: number, d: Quat): void {
  const a = rig.parent[j], pq = a < 0 ? rig.baseQ : rotOf(w, a), r = quat.norm(quat.mul(quat.inv(pq), quat.mul(d, rotOf(w, j)))); o.r.set(r, j * 4);
}
/** Bends hip-knee-ankle (or shoulder-elbow-wrist) so that c reaches `to`, keeping the side the joint bends to; `aim` is the wanted model-space orientation of c. */
export function reach(rig: Rig, o: Pose, w: World, a: number, b: number, c: number, to: V3, aim?: Quat): void {
  const A = posOf(w, a), B = posOf(w, b), C = posOf(w, c), lab = v3.len(v3.sub(B, A)), lbc = v3.len(v3.sub(C, B)), want = clamp(v3.len(v3.sub(to, A)), Math.abs(lab - lbc) + 1e-3, (lab + lbc) * 0.9995);
  const ab = v3.norm(v3.sub(B, A)), ac = v3.norm(v3.sub(C, A)), acos = (x: number) => Math.acos(clamp(x, -1, 1)); let bend = v3.cross(ac, ab); if (v3.len(bend) < 1e-4) bend = quat.rot(rotOf(w, b), [1, 0, 0]); bend = v3.norm(bend);
  const now = acos(v3.dot(ab, ac)), then = acos((lab * lab + want * want - lbc * lbc) / (2 * lab * want)), open0 = acos(v3.dot(v3.mul(ab, -1), v3.norm(v3.sub(C, B)))), open1 = acos((lab * lab + lbc * lbc - want * want) / (2 * lab * lbc));
  const q1 = quat.axis(bend, then - now), dir = v3.norm(v3.sub(to, A)), q2 = quat.between(ac, dir);
  const da = quat.mul(q2, q1); turn(rig, o, w, a, da);
  const a2 = quat.mul(da, rotOf(w, a)), b0 = quat.mul(q2, quat.mul(q1, quat.mul(quat.axis(bend, open0 - open1), rotOf(w, b)))); o.r.set(quat.norm(quat.mul(quat.inv(a2), b0)), b * 4);
  if (aim) o.r.set(quat.norm(quat.mul(quat.inv(b0), aim)), c * 4);
}

const M = m4.make(), I = m4.make(), R = m4.make();
/** Skinning matrices as three rows per bone, ready for the shader. */
export function skinRows(rig: Rig, w: World, root: Mat4, out: Float32Array): void {
  for (let j = 0; j < rig.n; j++) {
    m4.trs(M, [w.p[j * 3], w.p[j * 3 + 1], w.p[j * 3 + 2]], [w.q[j * 4], w.q[j * 4 + 1], w.q[j * 4 + 2], w.q[j * 4 + 3]], 1); m4.mul(I, M, rig.inverse.subarray(j * 16, j * 16 + 16)); m4.mul(R, root, I);
    const o = j * 12; for (let r = 0; r < 3; r++) { out[o + r * 4] = R[r]; out[o + r * 4 + 1] = R[r + 4]; out[o + r * 4 + 2] = R[r + 8]; out[o + r * 4 + 3] = R[r + 12]; }
  }
}
