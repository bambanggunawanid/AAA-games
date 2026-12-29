/** Skeletons without a scene graph: sampled clips, blending, forward kinematics and two-bone reaches. Unit scale throughout. */
import type { Gltf } from './files.ts';
import { type Mat4, type Quat, type V3, clamp, quantiles, quat, smooth, v3, whole } from './math.ts';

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

/** Clips by name. Bones are matched by name, so the clips of one rider also drive another. `only`: just this one. */
export function readClips(src: Gltf, rig: Rig, own = makeRig(src), only?: string): Map<string, Clip> {
  const out = new Map<string, Clip>(), leg = (r: Rig) => Math.abs(r.restP[(r.at.get('thigh_l') ?? 0) * 3 + 1] - r.restP[(r.at.get('foot_l') ?? 0) * 3 + 1]) || 1, k = leg(rig) / leg(own);
  for (const a of src.animations) {
    if (only !== undefined && a.name !== only) continue; const c: Clip = { name: a.name, duration: a.duration, t: [], r: [] };
    /** Most bones only turn and many do not even do that: what never changes needs one key, and none where it is the rest pose, which sampling starts from. */
    const keep = (to: Track[], t: Track, rest: Float32Array, n: number) => {
      const v = t.v, same = (o: ArrayLike<number>, at: number, sign = 1) => { for (let i = 0; i < v.length; i++) if (Math.abs(v[i] - o[at + i % n] * sign) > 2e-5) return false; return true; };
      if (same(rest, t.j * n) || n === 4 && same(rest, t.j * n, -1)) return; to.push(same(v, 0) ? { ...t, times: t.times.slice(0, 1), v: v.slice(0, n) as Float32Array } : t);
    };
    for (const ch of a.channels) {
      const name = src.nodes[ch.node].name, j = rig.at.get(name), from = own.at.get(name); if (j === undefined || from === undefined || ch.path === 'scale') continue;
      if (ch.path === 'rotation') keep(c.r, { j, times: ch.times, v: ch.values, step: ch.step }, rig.r0, 4);
      else { const v = new Float32Array(ch.values.length); for (let i = 0; i < v.length; i++) v[i] = rig.t0[j * 3 + i % 3] + (ch.values[i] - own.t0[from * 3 + i % 3]) * k; keep(c.t, { j, times: ch.times, v, step: ch.step }, rig.t0, 3); }
    }
    out.set(a.name, c);
  }
  return out;
}
/** Bone j and everything that hangs on it, parents first. */
export const below = (rig: Rig, j: number): number[] => rig.order.filter(k => { for (let a = k; a >= 0; a = rig.parent[a]) if (a === j) return true; return false; });

let lo = 0, hi = 0, part = 0;
/** Finds the two keys around t. Keys are nearly always evenly spaced, so the first guess is right. */
function seek(k: Track, t: number): void {
  const T = k.times, n = T.length - 1; lo = hi = part = 0; if (n <= 0 || t <= T[0]) return; if (t >= T[n]) { lo = hi = n; return; }
  lo = Math.min(n - 1, (t - T[0]) / (T[n] - T[0]) * n | 0); if (T[lo] > t || T[lo + 1] <= t) { lo = 0; hi = n; while (hi - lo > 1) { const m = (lo + hi) >> 1; if (T[m] <= t) lo = m; else hi = m; } }
  hi = lo + 1; part = k.step ? 0 : (t - T[lo]) / (T[hi] - T[lo]);
}
export function sample(rig: Rig, c: Clip, time: number, loop: boolean, o: Pose): void {
  o.t.set(rig.t0); o.r.set(rig.r0); const t = loop && c.duration > 0 ? ((time % c.duration) + c.duration) % c.duration : clamp(time, 0, c.duration);
  for (const k of c.t) { seek(k, t); const a = lo * 3, b = hi * 3, j = k.j * 3, g = 1 - part; o.t[j] = k.v[a] * g + k.v[b] * part; o.t[j + 1] = k.v[a + 1] * g + k.v[b + 1] * part; o.t[j + 2] = k.v[a + 2] * g + k.v[b + 2] * part; }
  for (const k of c.r) { seek(k, t); mixQuat(o.r, k.j * 4, k.v, lo * 4, k.v, hi * 4, part); }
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

/** Positions and orientations of all bones in model space, or of some of them, parents first. */
export function forward(rig: Rig, o: Pose, w: World, order: readonly number[] = rig.order): void {
  const { p, q } = w, { t, r } = o;
  for (const j of order) {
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
  const a2 = quat.mul(da, rotOf(w, a)), b0 = quat.mul(q2, quat.mul(q1, quat.mul(quat.axis(bend, open1 - open0), rotOf(w, b)))); o.r.set(quat.norm(quat.mul(quat.inv(a2), b0)), b * 4);
  if (aim) o.r.set(quat.norm(quat.mul(quat.inv(b0), aim)), c * 4);
}

/** What an overlay needs to know: chest, the bone below it that bends along, all bones down to the hips, and which bones hang on the chest. */
export interface Upper { chest: number; back: number; trunk: number[]; mask: Float32Array }
export function upper(rig: Rig, chest: number, back: number): Upper { const mask = new Float32Array(rig.n), up: number[] = []; for (const j of below(rig, chest)) if (j !== chest) mask[j] = 1; for (let k = chest; k >= 0; k = rig.parent[k]) up.unshift(k); return { chest, back, trunk: up, mask }; }
/** Lays the upper body of one pose over another, whatever the legs do: the chest comes to face where it faces in `b`, turned by `by` in model space, and the back gives its share.
 *  `w` must hold the world of `b`; afterwards it holds that of the bones up to the chest of `a`. */
export function overlay(rig: Rig, u: Upper, a: Pose, b: Pose, f: number, by: Quat, w: World): void {
  if (f <= 0.0005) return; const want = quat.mul(by, rotOf(w, u.chest)); blend(a, b, f, u.mask); forward(rig, a, w, u.trunk);
  const d = quat.mul(want, quat.inv(rotOf(w, u.chest))); turn(rig, a, w, u.back, quat.nlerp([0, 0, 0, 1], d, f * 0.4)); forward(rig, a, w, u.trunk);
  const j = u.chest, p = rig.parent[j], local = quat.mul(quat.inv(p < 0 ? rig.baseQ : rotOf(w, p)), want); a.r.set(quat.nlerp(a.r.subarray(j * 4, j * 4 + 4), local, f), j * 4); forward(rig, a, w, u.trunk);
}

/** Skinning matrices as three rows per bone, ready for the shader. */
export function skinRows(rig: Rig, w: World, root: Mat4, out: Float32Array): void {
  const { p, q } = w, I = rig.inverse;
  for (let j = 0; j < rig.n; j++) {
    const x = q[j * 4], y = q[j * 4 + 1], z = q[j * 4 + 2], s = q[j * 4 + 3], px = p[j * 3], py = p[j * 3 + 1], pz = p[j * 3 + 2], i = j * 16, o = j * 12;
    const xx = 1 - 2 * (y * y + z * z), xy = 2 * (x * y - s * z), xz = 2 * (x * z + s * y), yx = 2 * (x * y + s * z), yy = 1 - 2 * (x * x + z * z), yz = 2 * (y * z - s * x), zx = 2 * (x * z - s * y), zy = 2 * (y * z + s * x), zz = 1 - 2 * (x * x + y * y);
    for (let r = 0; r < 3; r++) {
      const a = root[r], b = root[r + 4], c = root[r + 8], ax = a * xx + b * yx + c * zx, ay = a * xy + b * yy + c * zy, az = a * xz + b * yz + c * zz, at = a * px + b * py + c * pz + root[r + 12], k = o + r * 4;
      out[k] = ax * I[i] + ay * I[i + 1] + az * I[i + 2]; out[k + 1] = ax * I[i + 4] + ay * I[i + 5] + az * I[i + 6]; out[k + 2] = ax * I[i + 8] + ay * I[i + 9] + az * I[i + 10]; out[k + 3] = ax * I[i + 12] + ay * I[i + 13] + az * I[i + 14] + at;
    }
  }
}

/* ---------- limbs that know the body ---------- */

/** What the limbs keep out of, measured once from the skinned mesh: capsules between two points that ride on bones. */
export interface Body { bone: Int16Array; at: Float32Array; r: Float32Array; upper: number; fore: [number, number]; hand: number }
const PARTS = 9, HEAD = 4, THIGH = 5, CALF = 7;   // 0 1 belly left and right, 2 3 chest, 4 helmet, 5 6 thighs, 7 8 calves

/** Sizes of the body from the drawn mesh itself, loose shirt and helmet included, so that every character brings its own. */
export const makeBody = (src: Gltf, rig: Rig): Body => whole(bodyInPieces(rig, whole(nearBones(src, rig))));
/** The corners of the second level of detail, sorted by the bone that each hangs on most. */
export function* nearBones(src: Gltf, rig: Rig): Generator<void, V3[][]> {
  const node = src.nodes.find(n => n.skin >= 0 && n.mesh >= 0 && n.name.endsWith('LOD1')) ?? src.nodes.find(n => n.skin >= 0 && n.mesh >= 0), mesh = src.meshes[node?.mesh ?? 0], near: V3[][] = rig.names.map(() => []);
  for (const p of mesh?.prims ?? []) {
    const P = p.attrs.POSITION, J = p.attrs.JOINTS_0, W = p.attrs.WEIGHTS_0; if (!P || !J || !W) continue;
    for (let i = 0; i < P.count; i++) { if (i % 1000 === 999) yield; let k = 0; for (let c = 1; c < 4; c++) if (W.data[i * 4 + c] > W.data[i * 4 + k]) k = c; near[J.data[i * 4 + k]]?.push([P.data[i * 3], P.data[i * 3 + 1], P.data[i * 3 + 2]]); }
  }
  return near;
}
/** The same as makeBody, with a stop now and then. */
export function* bodyInPieces(rig: Rig, near: readonly V3[][]): Generator<void, Body> {
  const at = (n: string) => rig.at.get(n) ?? 0, pos = (n: string) => posOf({ p: rig.restP, q: rig.restQ }, at(n)), of = (...n: string[]) => n.flatMap(x => (rig.at.has(x) ? near[at(x)] : [])), rank = quantiles();
  const o: Body = { bone: new Int16Array(PARTS * 2), at: new Float32Array(PARTS * 6), r: new Float32Array(PARTS * 2), upper: 0, fore: [0, 0], hand: 0 };
  const put = (part: number, end: number, bone: string, p: V3, r: number) => { const j = at(bone), k = part * 2 + end; o.bone[k] = j; o.at.set(quat.rot(quat.inv(rig.restQ.subarray(j * 4, j * 4 + 4)), v3.sub(p, pos(bone))), k * 3); o.r[k] = r; };
  /** Thickness around the line a to b, in its first and its second half. */
  const around = (pts: V3[], a: V3, b: V3, f: number, none: number): [number, number] => { const d = v3.sub(b, a), l = v3.len(d) || 1, u = v3.mul(d, 1 / l), half: number[][] = [[], []]; for (const p of pts) { const q = v3.sub(p, a), t = v3.dot(q, u) / l; if (t > 0.05 && t < 1) half[t < 0.5 ? 0 : 1].push(v3.len(v3.mad(q, u, -t * l))); } const r0 = rank(half[0], f, none); return [r0, rank(half[1], f, r0)]; };
  // the trunk is wider than deep: two capsules side by side, through sections at the hips, the waist and the chest
  const trunk = of('pelvis', 'spine_01', 'spine_02', 'spine_03'), hip = pos('pelvis'), waist = pos('spine_03'), neck = pos('neck_01'), section = (c: V3, axis: V3) => {
    const u = v3.norm(axis), e = v3.norm(v3.cross([1, 0, 0], u)), xs: number[] = [], es: number[] = []; for (const p of trunk) { const q = v3.sub(p, c); if (Math.abs(v3.dot(q, u)) < 0.05) { xs.push(p[0]); es.push(v3.dot(q, e)); } }
    const lo = rank(es, 0.06, -0.13), hi = rank(es, 0.94, 0.13), r = Math.max(0.06, (hi - lo) / 2), w = clamp((rank(xs, 0.94, 0.16) - rank(xs, 0.06, -0.16)) / 2 - r, 0.005, r); return { r, w, p: v3.mad(c, e, (lo + hi) / 2) };
  };
  yield; const cut = [section(hip, v3.sub(waist, hip)), section(waist, v3.sub(neck, hip)), section(v3.mix(waist, neck, 0.55), v3.sub(neck, waist))], ride = ['pelvis', 'spine_03', 'spine_03']; yield;
  for (let k = 0; k < 4; k++) for (let e = 0; e < 2; e++) { const c = cut[(k >> 1) + e]; put(k, e, ride[(k >> 1) + e], v3.add(c.p, [k & 1 ? -c.w : c.w, 0, 0]), c.r); }
  const skull = of('head'), span = [0, 1, 2].map(i => { const v = skull.map(p => p[i]); return v.length > 5 ? [rank(v, 0.02, 0), rank(v, 0.98, 0)] : [pos('head')[i] + (i === 1 ? 0 : -0.1), pos('head')[i] + (i === 1 ? 0.2 : 0.1)]; }), mid = span.map(s => (s[0] + s[1]) / 2) as V3, r = (span[0][1] - span[0][0] + span[2][1] - span[2][0]) / 4, tall = Math.max(0, (span[1][1] - span[1][0]) / 2 - r);
  put(HEAD, 0, 'head', v3.sub(mid, [0, tall, 0]), r); put(HEAD, 1, 'head', v3.add(mid, [0, tall, 0]), r);
  yield; for (const [i, s] of ['l', 'r'].entries()) { const T = pos(`thigh_${s}`), K = pos(`calf_${s}`), A = pos(`foot_${s}`), t = around(of(`thigh_${s}`), T, K, 0.7, 0.09), c = around(of(`calf_${s}`), K, A, 0.6, 0.065); put(THIGH + i, 0, `thigh_${s}`, T, t[0]); put(THIGH + i, 1, `calf_${s}`, K, (t[1] + c[0]) / 2); put(CALF + i, 0, `calf_${s}`, K, (t[1] + c[0]) / 2); put(CALF + i, 1, `foot_${s}`, A, c[1]); yield; }
  const S = pos('upperarm_l'), E = pos('lowerarm_l'), H = pos('hand_l'), M = rig.at.has('middle_01_l') ? pos('middle_01_l') : v3.mad(H, v3.norm(v3.sub(H, E)), 0.1), u = around(of('upperarm_l'), S, E, 0.5, 0.05);
  o.upper = (u[0] + u[1]) / 2; o.fore = around(of('lowerarm_l'), E, H, 0.8, 0.035); o.hand = Math.max(...around(of('hand_l'), H, M, 0.75, 0.04)); return o;
}

/* the nearest points of two segments: vector from the second to the first, its length, and where along each. An array, for a variable of the file makes a new object out of every number it is given */
const nearest = new Float64Array(6);
/** Segment a-b of p, of which only the part from `lo` to `hi` counts, against c-d of q. Numbers are offsets into the arrays. */
function closest(p: Float32Array, a: number, b: number, lo: number, hi: number, q: Float32Array, c: number, d: number): void {
  const ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2], vx = q[d] - q[c], vy = q[d + 1] - q[c + 1], vz = q[d + 2] - q[c + 2], wx = p[a] - q[c], wy = p[a + 1] - q[c + 1], wz = p[a + 2] - q[c + 2];
  const uu = ux * ux + uy * uy + uz * uz + 1e-9, vv = vx * vx + vy * vy + vz * vz + 1e-9, uv = ux * vx + uy * vy + uz * vz, uw = ux * wx + uy * wy + uz * wz, vw = vx * wx + vy * wy + vz * wz, k = uu * vv - uv * uv;
  // nearly parallel: the middle of the counted part, not whichever end a rounding error picks
  let s = (uv * vw - uw * vv + 0.01 * uu * vv * (lo + hi) / 2) / (k + 0.01 * uu * vv); s = s < lo ? lo : s > hi ? hi : s;
  let t = (uv * s + vw) / vv; if (t < 0) t = 0; else if (t > 1) t = 1; s = (uv * t - uw) / uu; s = s < lo ? lo : s > hi ? hi : s;
  const hx = wx + ux * s - vx * t, hy = wy + uy * s - vy * t, hz = wz + uz * s - vz * t; nearest[0] = hx; nearest[1] = hy; nearest[2] = hz; nearest[3] = Math.sqrt(hx * hx + hy * hy + hz * hz); nearest[4] = s; nearest[5] = t;
}
/** Moves two joined points so that the spot `s` between them goes along the vector. */
function shove(x: Float32Array, a: number, b: number, ma: number, mb: number, s: number, dx: number, dy: number, dz: number): void {
  const u = (1 - s) * ma, v = s * mb, k = 1 / ((1 - s) * u + s * v + 1e-4); x[a] += dx * u * k; x[a + 1] += dy * u * k; x[a + 2] += dz * u * k; x[b] += dx * v * k; x[b + 1] += dy * v * k; x[b + 2] += dz * v * k;
}
/** Brings two joined points back to their distance. */
function tie(x: Float32Array, a: number, b: number, ma: number, mb: number, len: number): void {
  const dx = x[b] - x[a], dy = x[b + 1] - x[a + 1], dz = x[b + 2] - x[a + 2], l = Math.sqrt(dx * dx + dy * dy + dz * dz) || 1, k = (l - len) / l / (ma + mb); x[a] += dx * k * ma; x[a + 1] += dy * k * ma; x[a + 2] += dz * k * ma; x[b] -= dx * k * mb; x[b + 1] -= dy * k * mb; x[b + 2] -= dz * k * mb;
}
const gap = (x: Float32Array, a: number, b: number) => Math.hypot(x[b] - x[a], x[b + 1] - x[a + 1], x[b + 2] - x[a + 2]);

/** Height a hand must stay above at a place of the model frame. */
export type Floor = (x: number, z: number) => number;
/** Something beside him that arms have to stay out of: how many metres a point of the model frame is inside it, and the way out. */
export interface Wall { deep(x: number, y: number, z: number): number; out: V3 }
export interface Limbs {
  /** Knees leave the trunk and each other while the feet stay; what the knees cannot give, the back does. `low`: the least height of a knee. `w` is up to date before and after. */
  legs(o: Pose, w: World, dt: number, snap: boolean, low: number): void;
  /** Arms and hands go around the body and stay this side of a wall. `pin`: how firmly each hand keeps its height above the floor, left and right, 0..1. */
  arms(o: Pose, w: World, dt: number, snap: boolean, floor: Floor, pin: readonly [number, number], wall?: Wall | null): void;
}

export function makeLimbs(rig: Rig, body: Body): Limbs {
  const at = (n: string) => rig.at.get(n) ?? -1, arm = ['l', 'r'].map(s => [`upperarm_${s}`, `lowerarm_${s}`, `hand_${s}`, `middle_01_${s}`, `middle_03_${s}`].map(at)), leg = ['l', 'r'].map(s => [`thigh_${s}`, `calf_${s}`, `foot_${s}`].map(at)), spine = [at('spine_01'), at('spine_02')], chest = at('spine_03'), hips = at('pelvis');
  if ([...arm.flatMap(a => a.slice(0, 3)), ...leg.flat(), ...spine, chest, hips].some(j => j < 0)) return { legs() { }, arms() { } };
  const armSet = arm.map(a => below(rig, a[0])), joint = arm.map(a => a.slice(0, 3)), legSet = leg.map(a => below(rig, a[0])), hipSet = below(rig, hips), back = rig.order.filter(j => j === hips || spine.includes(j)), restX = quat.rot(quat.inv(rig.restQ.subarray(chest * 4, chest * 4 + 4)), [1, 0, 0]);
  const C = new Float32Array(PARTS * 6), R = body.r;
  /** The capsules from one part to another, where the bones have them now. */
  const place = (w: World, from: number, to: number) => { for (let k = from * 2; k < to * 2; k++) { const j = body.bone[k], v = quat.rot(rotOf(w, j), [body.at[k * 3], body.at[k * 3 + 1], body.at[k * 3 + 2]]); C[k * 3] = w.p[j * 3] + v[0]; C[k * 3 + 1] = w.p[j * 3 + 1] + v[1]; C[k * 3 + 2] = w.p[j * 3 + 2] + v[2]; } };

  /* arms: shoulder, elbow, wrist and fingers of both sides as points, 12 numbers a side */
  const raw = new Float32Array(24), goal = new Float32Array(24), x = new Float32Array(24), off = new Float32Array(24), len = new Float32Array(8), side = new Float32Array(3), way = new Float32Array(24); let busy = false, any = false, even = false;
  const thick = [body.upper, body.upper * 0.8, body.fore[0], body.fore[1], body.hand, body.hand * 0.9], mass = new Float32Array([0, 1, 1, 1, 0, 1, 1, 1]), held = [0, 0], above = [0, 0], FROM = [0.6, 0, 0], ball = new Float32Array(PARTS * 4), far = new Uint8Array(PARTS * 6);
  function relax(p: Float32Array, turns: number, floor: Floor, look: boolean, wall?: Wall | null): boolean {
    let any = false;
    for (let it = 0; it < turns; it++) {
      let hit = false;
      for (let k = 0; k < 2; k++) {
        const a = k * 12, m = k * 4, out = k ? -1 : 1;
        for (let g = 2; g >= 0; g--) for (let c = 0, u = a + g * 3; c < PARTS; c++) {
          if (g === 0 && c > THIGH + 1) break; const pair = (k * 3 + g) * PARTS + c; if (far[pair] && !(look && it === 0)) continue;
          // most pairs are ruled out by the balls around them
          const mx = (p[u] + p[u + 3]) / 2, my = (p[u + 1] + p[u + 4]) / 2, mz = (p[u + 2] + p[u + 5]) / 2, q = c * 4, ex = mx - ball[q], ey = my - ball[q + 1], ez = mz - ball[q + 2], sum = ball[q + 3] + len[m + g] / 2 + thick[g * 2], apart = ex * ex + ey * ey + ez * ez; if (look && it === 0) far[pair] = +(apart > (sum + 0.16) ** 2); if (apart > sum * sum) continue; closest(p, u, u + 3, FROM[g], 1, C, c * 6, c * 6 + 3); const hd = nearest[3], hs = nearest[4], ht = nearest[5], cr = R[c * 2] + (R[c * 2 + 1] - R[c * 2]) * ht, r = thick[g * 2] + (thick[g * 2 + 1] - thick[g * 2]) * hs + cr; if (hd >= r) continue;
          // deep inside the trunk the way out is the arm's own side, near the skin it is straight up from the skin
          const hx = nearest[0], hy = nearest[1], hz = nearest[2]; let nx = hx / (hd + 1e-6), ny = hy / (hd + 1e-6), nz = hz / (hd + 1e-6); if (c < HEAD) { const deep = (r - hd) / r, f = out * 3 * deep * deep; nx += side[0] * f; ny += side[1] * f; nz += side[2] * f; const l = 1 / (Math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6); nx *= l; ny *= l; nz *= l; }
          const b = hx * nx + hy * ny + hz * nz, go = Math.sqrt(Math.max(0, b * b - hd * hd + r * r)) - b; if (go > 1e-3) hit = true; shove(p, u, u + 3, mass[m + g], mass[m + g + 1], hs, nx * go, ny * go, nz * go);
        }
        for (let g = 2; g < 4; g++) { const u = a + g * 3, y = floor(p[u], p[u + 2]) + thick[4] * 0.8; if (p[u + 1] < y && mass[m + g] > 0.5) { if (y - p[u + 1] > 1e-3) hit = true; p[u + 1] = y; } }
        if (wall) for (let g = 1; g < 4; g++) { const u = a + g * 3, d = wall.deep(p[u], p[u + 1], p[u + 2]) + thick[4]; if (d > 0) { if (d > 1e-3) hit = true; for (let i = 0; i < 3; i++) p[u + i] += wall.out[i] * d; } }
      }
      // one arm against the other
      for (let g = 1; g < 3; g++) for (let h = 1; h < 3; h++) { const u = g * 3, v = 12 + h * 3; closest(p, u, u + 3, 0, 1, p, v, v + 3); const hd = nearest[3], hs = nearest[4], ht = nearest[5], r = thick[g * 2] + (thick[g * 2 + 1] - thick[g * 2]) * hs + thick[h * 2] + (thick[h * 2 + 1] - thick[h * 2]) * ht; if (hd >= r) continue; const q = (r - hd) / 2 / (hd + 1e-6), dx = nearest[0] * q, dy = nearest[1] * q, dz = nearest[2] * q; if (r - hd > 1e-3) hit = true; shove(p, u, u + 3, mass[g], mass[g + 1], hs, dx, dy, dz); shove(p, v, v + 3, mass[4 + h], mass[5 + h], ht, -dx, -dy, -dz); }
      if (!hit && it > (held[0] + held[1] > 0 ? 1 : -1)) return any; any ||= hit;
      for (let k = 0; k < 2; k++) { const a = k * 12, m = k * 4; tie(p, a + 6, a + 9, mass[m + 2], mass[m + 3], len[m + 2]); if (gap(p, a + 3, a + 9) < len[m + 3]) tie(p, a + 3, a + 9, 0.02, 1, len[m + 3]); tie(p, a + 3, a + 6, mass[m + 1], mass[m + 2], len[m + 1]); tie(p, a, a + 3, 0, 1, len[m]); }
    }
    return any;
  }

  /* legs: hip, knee, ankle of both sides, 9 numbers a side */
  const L = new Float32Array(18), L0 = new Float32Array(18), swing = [0, 0], SWING = 0.85, GIVE = 0.045, OUT = 1.2, BOW = 0.4, clear = new Uint8Array(20), want = [0, 0]; let lift = 0, bow = 0, late = false;
  /** How deep the thigh (0) or the calf (1) of leg k is in a part of the trunk or the helmet. The upper thigh always touches the belly and does not count,
   *  and knees press the loose shirt flat: a tuck with the chest on the knees must stay low. */
  const against = (k: number, g: number, c: number) => { const u = k * 9 + g * 3, t = (THIGH + g * 2 + k) * 2; closest(L, u, u + 3, g ? 0 : 0.55, g ? 0.7 : 1, C, c * 6, c * 6 + 3); return R[t] + (R[t + 1] - R[t]) * nearest[4] + R[c * 2] + (R[c * 2 + 1] - R[c * 2]) * nearest[5] - GIVE - nearest[3]; };
  /** How far leg k must open or close, as an angle about the line from hip to ankle. */
  const knee = (k: number, from: Float32Array) => { const h = k * 9, ax = v3.norm([from[h + 6] - from[h], from[h + 7] - from[h + 1], from[h + 8] - from[h + 2]]), perp = (y: Float32Array): V3 => { const d: V3 = [y[h + 3] - from[h], y[h + 4] - from[h + 1], y[h + 5] - from[h + 2]]; return v3.mad(d, ax, -v3.dot(d, ax)); }, p = perp(L0), q = perp(L); return { ax, a: Math.atan2(v3.dot(v3.cross(p, q), ax), v3.dot(p, q)) * smooth(0.01, 0.05, v3.len(p)), p }; };
  const spin = (k: number, a: number, ax: V3, p: V3) => { const h = k * 9, d = v3.sub([L0[h + 3], L0[h + 4], L0[h + 5]], [L0[h], L0[h + 1], L0[h + 2]]), al = v3.dot(d, ax), q = quat.rot(quat.axis(ax, a), p); for (let i = 0; i < 3; i++) L[h + 3 + i] = L0[h + i] + ax[i] * al + q[i]; };

  return {
    legs(o, w, dt, snap, low) {
      for (let k = 0; k < 2; k++) for (let i = 0; i < 3; i++) for (let c = 0; c < 3; c++) L[k * 9 + i * 3 + c] = w.p[leg[k][i] * 3 + c]; L0.set(L);
      const S = posOf(w, hips), across = quat.rot(rotOf(w, chest), restX), apart = v3.norm([L[3] - L[12], L[4] - L[13], L[5] - L[14]]);
      // at a high frame rate every second answer will do: knees and back are eased towards it anyway
      late = !snap && !late && dt < 0.022; if (!late) { place(w, 0, HEAD + 1); want[0] = want[1] = bow = 0; }
      for (let it = late ? 8 : 0; it < 8; it++) {
        let hit = false;
        // out of the trunk and, where it can choose, away from the other knee
        for (let k = 0; k < 2; k++) for (let g = 0; g < 2; g++) for (let c = 0; c <= HEAD; c++) { if (it && clear[(k * 2 + g) * 5 + c]) continue; const go = against(k, g, c); if (!it) clear[(k * 2 + g) * 5 + c] = +(go < -0.16); if (go <= 0) continue; hit = true; const hs = nearest[4], q = go / (nearest[3] + 1e-6) / Math.max(0.4, g ? 1 - hs : hs), K = k * 9 + 3, e = (k ? -go : go) * OUT; L[K] += nearest[0] * q + apart[0] * e; L[K + 1] += nearest[1] * q + apart[1] * e; L[K + 2] += nearest[2] * q + apart[2] * e; }
        for (let g = 0; g < 2; g++) for (let h = 0; h < 2; h++) { const u = g * 3, v = 9 + h * 3, t = (THIGH + g * 2) * 2, s = (THIGH + h * 2 + 1) * 2; closest(L, u, u + 3, g ? 0 : 0.4, g ? 0.85 : 1, L, v, v + 3); const hx = nearest[0], hy = nearest[1], hz = nearest[2], hd = nearest[3], hs = nearest[4], ht = nearest[5]; if (h ? ht > 0.85 : ht < 0.3) continue; const go = R[t] + (R[t + 1] - R[t]) * hs + R[s] + (R[s + 1] - R[s]) * ht - hd; if (go <= 0) continue; hit = true; const q = go / 2 / (hd + 1e-6), e = q / Math.max(0.4, g ? 1 - hs : hs), f = q / Math.max(0.4, h ? 1 - ht : ht); L[3] += hx * e; L[4] += hy * e; L[5] += hz * e; L[12] -= hx * f; L[13] -= hy * f; L[14] -= hz * f; }
        if (!hit) break; let moved = 0; for (let k = 0; k < 2; k++) { const n = knee(k, L0), a = clamp(n.a, -SWING, SWING); moved = Math.max(moved, Math.abs(a - want[k])); want[k] = a; spin(k, want[k], n.ax, n.p); }
        for (let k = 0; k < 2; k++) { const K = k * 9 + 4; if (L[K] < low) L[K] = low; }
        // what the knees cannot give the back does: it straightens a little
        let more = 0; for (let k = 0; k < 2; k++) for (let c = 2; c < HEAD; c++) { if (clear[k * 10 + c]) continue; const go = against(k, 0, c) - 0.01; if (go <= 0) continue; const ht = nearest[5], lever = v3.sub([C[c * 6] + (C[c * 6 + 3] - C[c * 6]) * ht, C[c * 6 + 1] + (C[c * 6 + 4] - C[c * 6 + 1]) * ht, C[c * 6 + 2] + (C[c * 6 + 5] - C[c * 6 + 2]) * ht], S), way = v3.cross(across, lever), gain = (way[0] * nearest[0] + way[1] * nearest[1] + way[2] * nearest[2]) / (nearest[3] + 1e-6); if (gain > 0) more = Math.max(more, go * gain / (gain * gain + 0.03)); }
        more = Math.min(more, BOW - bow); if (moved < 0.004 && more < 0.004) break; if (more > 1e-4) { bow += more; const q = quat.axis(across, -more); for (let k = 0; k < HEAD * 2 + 2; k++) { const v = quat.rot(q, [C[k * 3] - S[0], C[k * 3 + 1] - S[1], C[k * 3 + 2] - S[2]]); for (let i = 0; i < 3; i++) C[k * 3 + i] = S[i] + v[i]; } }
      }
      for (let k = 0; k < 2; k++) { swing[k] = snap ? want[k] : want[k] + (swing[k] - want[k]) * Math.exp(-16 * dt); if (Math.abs(swing[k]) < 1e-4) continue; const n = knee(k, L0), [a, b, c] = leg[k], q = quat.axis(n.ax, swing[k]), foot = rotOf(w, c), shin = quat.mul(q, rotOf(w, b)); turn(rig, o, w, a, q); o.r.set(quat.norm(quat.mul(quat.inv(shin), foot)), c * 4); forward(rig, o, w, legSet[k]); }
      lift = snap ? bow : bow + (lift - bow) * Math.exp(-14 * dt); if (lift < 1e-4) return;
      const keep = leg.map(([a, , c]) => ({ hip: rotOf(w, a), at: posOf(w, c), foot: rotOf(w, c) })); turn(rig, o, w, hips, quat.axis(across, -lift / 2)); forward(rig, o, w, back); for (const j of spine) { turn(rig, o, w, j, quat.axis(across, -lift / 4)); forward(rig, o, w, back); }
      leg.forEach(([a], k) => o.r.set(quat.norm(quat.mul(quat.inv(rotOf(w, hips)), keep[k].hip)), a * 4)); forward(rig, o, w, hipSet); leg.forEach(([a, b, c], k) => { reach(rig, o, w, a, b, c, keep[k].at, keep[k].foot); forward(rig, o, w, legSet[k]); });
    },
    arms(o, w, dt, snap, floor, pin, wall) {
      place(w, 0, PARTS); for (let c = 0; c < PARTS; c++) { const q = c * 6; for (let i = 0; i < 3; i++) ball[c * 4 + i] = (C[q + i] + C[q + 3 + i]) / 2; ball[c * 4 + 3] = gap(C, q, q + 3) / 2 + Math.max(R[c * 2], R[c * 2 + 1]); }
      side.set(quat.rot(rotOf(w, chest), restX));
      for (let k = 0; k < 2; k++) {
        const [a, b, c, m1, m3] = arm[k], h = k * 12, m = k * 4; for (let i = 0; i < 3; i++) { raw[h + i] = w.p[a * 3 + i]; raw[h + 3 + i] = w.p[b * 3 + i]; raw[h + 6 + i] = w.p[c * 3 + i]; raw[h + 9 + i] = m1 < 0 ? w.p[c * 3 + i] * 1.4 - w.p[b * 3 + i] * 0.4 : m3 < 0 ? w.p[m1 * 3 + i] : (w.p[m1 * 3 + i] + w.p[m3 * 3 + i]) / 2; }
        len[m] = gap(raw, h, h + 3); const B = len[m + 1] = gap(raw, h + 3, h + 6), H = len[m + 2] = gap(raw, h + 6, h + 9); len[m + 3] = Math.min(gap(raw, h + 3, h + 9), Math.sqrt(B * B + H * H + 0.7 * B * H)); held[k] = pin[k]; above[k] = raw[h + 7] - floor(raw[h + 6], raw[h + 8]);
      }
      // as with the legs every second answer will do at a high frame rate, unless steel is beside him: the arms are eased towards it anyway
      even = !snap && !wall && !even && dt < 0.022; if (!even) { goal.set(raw); any = relax(goal, 5, floor, true, wall); for (let i = 0; i < 24; i++) way[i] = goal[i] - raw[i]; } if (!any && !busy) return;
      // eased towards the free pose, then once more around whatever lies between
      const f = snap ? 0 : Math.exp(-20 * dt); let rest = 0; for (let i = 0; i < 24; i++) { off[i] = way[i] + (off[i] - way[i]) * f; x[i] = raw[i] + off[i]; rest += Math.abs(off[i]); }
      if (!any && rest < 1e-3) { off.fill(0); busy = false; return; } busy = true; if (!even) relax(x, 4, floor, false, wall);
      for (let k = 0; k < 2; k++) {
        const [a, b, c] = arm[k], h = k * 12, hand = rotOf(w, c), d0 = v3.norm([raw[h + 9] - raw[h + 6], raw[h + 10] - raw[h + 7], raw[h + 11] - raw[h + 8]]), d1 = v3.norm([x[h + 9] - x[h + 6], x[h + 10] - x[h + 7], x[h + 11] - x[h + 8]]), W: V3 = [x[h + 6], x[h + 7], x[h + 8]], S = posOf(w, a); for (let i = 0; i < 12; i++) off[h + i] = x[h + i] - raw[h + i];
        reach(rig, o, w, a, b, c, W); forward(rig, o, w, joint[k]); const ax = v3.norm(v3.sub(posOf(w, c), S)), perp = (d: V3) => v3.mad(d, ax, -v3.dot(d, ax)), p = perp(v3.sub(posOf(w, b), S)), q = perp([x[h + 3] - S[0], x[h + 4] - S[1], x[h + 5] - S[2]]), roll = Math.atan2(v3.dot(v3.cross(p, q), ax), v3.dot(p, q)) * smooth(0.005, 0.04, Math.min(v3.len(p), v3.len(q)));
        turn(rig, o, w, a, quat.axis(ax, roll)); forward(rig, o, w, joint[k]); o.r.set(quat.norm(quat.mul(quat.inv(rotOf(w, b)), quat.mul(quat.between(d0, d1), hand))), c * 4); forward(rig, o, w, armSet[k]);
      }
    },
  };
}
