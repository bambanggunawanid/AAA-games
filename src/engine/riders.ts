/** Riders and boards: chooses and blends the recorded poses, keeps feet on the deck and gloves on the road, and hands the result to the scene. */
import type { Appearance, RiderNetState } from '../net/types.ts';
import type { RiderState } from '../game/types.ts';
import type { Shared } from './engine.ts';
import { type Clip, type Pose, type Rig, type World, blend, forward, makeBody, makeLimbs, makePose, makeRig, makeWorld, posOf, reach, readClips, rotOf, sample, skinRows, turn } from './skeleton.ts';
import { type Mat4, type Quat, type V3, clamp, damp, m4, mix, quat, sat, smooth, v3, wrapPi } from './math.ts';

export interface RiderView { id: string; look: Appearance; state: RiderNetState & Partial<RiderState>; up: V3; hero?: boolean }
export interface Riders {
  draw(views: RiderView[], dt: number, time: number, eye: V3, ground: (x: number, z: number, s: number) => number): void;
  /** Top of the helmet, the gloves and the two rear wheels of a rider drawn in the last frame. */
  head(id: string): V3 | null; glove(id: string): V3 | null; wheels(id: string): V3[] | null;
  /** The previous pose is not a neighbour of the next one (respawn, cut). */
  jump(id: string): void;
  /** Everybody takes the pose of the moment at once. For pictures after a leap in time. */
  settle(): void;
}
const F = { Pushing: 1, Crashed: 2, Airborne: 4, HandDown: 8, Finished: 16, Braking: 32 };
const lin = (c: number): number[] => [c >> 16 & 255, c >> 8 & 255, c & 255].map(x => { x /= 255; return x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4; });
const LOOP = new Set(['idle', 'cruise', 'tuck', 'push', 'cheer', 'airbrake', 'carve_heel', 'carve_toe', 'slide_heel', 'slide_toe']);

/** Ankles of both feet through each clip: position and orientation, left then right, 14 numbers a sample. */
interface Steps { n: number; data: Float32Array }
function footsteps(clips: Map<string, Clip>, rig: Rig): Map<string, Steps> {
  const out = new Map<string, Steps>(), o = makePose(rig), w = makeWorld(rig), feet = ['foot_l', 'foot_r'].map(n => rig.at.get(n) ?? 0);
  for (const [name, c] of clips) { const n = Math.max(2, Math.round(c.duration * 30) + 1), data = new Float32Array(n * 14); for (let i = 0; i < n; i++) { sample(rig, c, c.duration * i / (n - 1), false, o); forward(rig, o, w); feet.forEach((f, k) => { data.set([...posOf(w, f), ...rotOf(w, f)], i * 14 + k * 7); }); } out.set(name, { n, data }); }
  return out;
}

export function createRiders(s: Shared): Riders | null {
  const { lib, scene } = s, a = lib.gltf.get('rider_a'); if (!a?.skins.length) return null;
  // the motion comes in a file of its own and is matched to each body by bone names
  const rigA = makeRig(a), b = lib.gltf.get('rider_b'), motion = lib.gltf.get('rider_anim'), src = motion?.animations.length && motion.skins.length ? motion : a, own = src === a ? rigA : makeRig(src), steps = footsteps(readClips(src, own, own), own), kits = [{ rig: rigA, clips: readClips(src, rigA, own), body: makeBody(a, rigA), model: 'rider_a' }]; if (b?.skins.length) { const r = makeRig(b); kits.push({ rig: r, clips: readClips(src, r, own), body: makeBody(b, r), model: 'rider_b' }); }
  const piv = (n: string): V3 => lib.models.get(`board/${n}`)?.pivot ?? [0, 0, 0], mountNode = lib.gltf.get('board')?.nodes.find(n => n.name === 'mount'), DECK = mountNode?.t[1] ?? 0.118, WHEEL = 0.036;

  const level = (v: RiderView, eye: V3): [number, number] => { const d = v3.len(v3.sub([v.state.x, v.state.y, v.state.z], eye)); return [d, v.hero || d < 7 ? 0 : d < 22 ? 1 : 2]; };

  class Actor {
    kit; rig: Rig; clips: Map<string, Clip>; pose: Pose; tmp: Pose; w: World; rows: Float32Array; was: Float32Array; seen = 0; fresh = true;
    // eased weights
    tuck = 0; heel = 0; toe = 0; slide = 0; side = 0; arms = 0; push = 0; air = 0; still = 0; cheer = 0; bump = 0; lean = 0; crashT = -1; stride = 0; clock = Math.random() * 10; spin = 0; look = 0; hand = 0; low = 0; down = [0, 0]; near = false;
    /** Where the ankles belong now, blended in the frame of the deck so that they never drift. */
    feet = new Float32Array(14); drop: number; limbs; armed: number[]; held = new Float32Array(24);
    parts = new Map<string, { m: Mat4; prev: Mat4 }>(); head: V3 = [0, 0, 0]; glove: V3 | null = null; rear: V3[] = []; loose: { p: V3; v: V3; q: Quat; w: V3 } | null = null; root = m4.make(); bone: Record<string, number>;
    constructor(body: number) {
      this.kit = kits[Math.min(body, kits.length - 1)]; this.rig = this.kit.rig; this.clips = this.kit.clips; this.pose = makePose(this.rig); this.tmp = makePose(this.rig); this.w = makeWorld(this.rig); this.rows = new Float32Array(this.rig.n * 12); this.was = this.rows.slice();
      this.limbs = makeLimbs(this.rig, this.kit.body); this.drop = this.rig.restP[(this.rig.at.get('foot_l') ?? 0) * 3 + 1] - own.restP[(own.at.get('foot_l') ?? 0) * 3 + 1];
      this.bone = Object.fromEntries(['pelvis', 'spine_01', 'spine_02', 'spine_03', 'neck_01', 'head', 'thigh_l', 'calf_l', 'foot_l', 'thigh_r', 'calf_r', 'foot_r', 'upperarm_l', 'lowerarm_l', 'hand_l', 'upperarm_r', 'lowerarm_r', 'hand_r'].map(n => [n, this.rig.at.get(n) ?? -1])); this.armed = ['upperarm_l', 'lowerarm_l', 'hand_l', 'upperarm_r', 'lowerarm_r', 'hand_r'].map(n => this.bone[n]);
    }
    part(name: string) { let e = this.parts.get(name); if (!e) this.parts.set(name, e = { m: m4.make(), prev: m4.make() }); else { const k = e.prev; e.prev = e.m; e.m = k; } return e; }
    mixIn(name: string, w: number, t = this.clock) { if (w < 0.002) return; const c = this.clips.get(name); if (!c) return; sample(this.rig, c, t, LOOP.has(name), this.tmp); blend(this.pose, this.tmp, Math.min(1, w)); this.step(name, Math.min(1, w), t); }
    step(name: string, w: number, t: number) {
      const f = steps.get(name), c = this.clips.get(name); if (!f || !c) return; const u = LOOP.has(name) ? ((t % c.duration) + c.duration) % c.duration : clamp(t, 0, c.duration), x = u / c.duration * (f.n - 1), i = Math.min(x | 0, f.n - 2), k = x - i, o = this.feet;
      for (let a = 0; a < 14; a += 7) { let d = 0; for (let b = 3; b < 7; b++) d += f.data[i * 14 + a + b] * o[a + b]; const g = d < 0 ? -1 : 1; for (let b = 0; b < 7; b++) { const v = f.data[i * 14 + a + b] * (1 - k) + f.data[(i + 1) * 14 + a + b] * k; o[a + b] += ((b > 2 ? v * g : v) - o[a + b]) * w; } }
    }

    /** Where two poses lie half a turn apart a blend changes its way round from one frame to the next; an arm takes the time an arm needs. */
    calm(most: number, snap: boolean) {
      const r = this.pose.r, h = this.held; this.armed.forEach((j, i) => { const a = i * 4, b = j * 4; if (!snap) { let d = 0; for (let k = 0; k < 4; k++) d += h[a + k] * r[b + k]; const angle = 2 * Math.acos(Math.min(1, Math.abs(d))); if (angle > most) r.set(quat.nlerp(h.subarray(a, a + 4), r.subarray(b, b + 4), most / angle), b); } for (let k = 0; k < 4; k++) h[a + k] = r[b + k]; });
    }

    /** Where the front of a bone points now; everybody faces +Z at rest. */
    facing(j: number): V3 { const o = j * 4, r = this.rig.restQ; return v3.norm(quat.rot(rotOf(this.w, j), quat.rot(quat.inv([r[o], r[o + 1], r[o + 2], r[o + 3]]), [0, 0, 1]))); }

    update(v: RiderView, dt: number, time: number, ground: (x: number, z: number, s: number) => number, close: boolean) {
      const st = v.state, flags = st.flags, speed = st.speed ?? Math.hypot(st.vx, st.vy, st.vz), snap = this.fresh, go = (x: number, to: number, rate: number) => (snap ? to : damp(x, to, rate, dt)), crashed = (flags & F.Crashed) !== 0;
      this.clock += dt * (0.8 + 0.4 * sat(speed / 25)); const slid = sat(st.slide), dir = Math.abs(st.board) > 0.12 ? Math.sign(st.board) : -Math.sign(st.lean || 1);
      this.lean = go(this.lean, st.lean, 14); this.tuck = go(this.tuck, sat(st.crouch), 12); this.slide = go(this.slide, slid, 11); this.side = go(this.side, slid > 0.05 ? dir : this.side, 14); const free = 1 - this.slide;
      this.heel = Math.max(0, -this.lean) * free; this.toe = Math.max(0, this.lean) * free; const pushing = (flags & F.Pushing) !== 0; this.push = go(this.push, pushing ? 1 : 0, 9); this.arms = go(this.arms, st.brake ?? (flags & F.Braking ? 1 : 0), 7); this.air = go(this.air, flags & F.Airborne ? 1 : 0, 9);
      this.still = go(this.still, speed < 0.35 && !pushing && !crashed ? 1 : 0, 4); this.cheer = go(this.cheer, flags & F.Finished && speed < 7 ? 1 : 0, 3); this.bump = go(this.bump, st.bump ?? 0, 22); this.stride = pushing ? (st.push !== undefined && st.push >= 0 ? st.push : (this.stride + dt / 0.9) % 1) : this.stride; this.hand = go(this.hand, flags & F.HandDown ? 1 : 0, 13);

      /* the frame the board stands in: up from the road, forward from the heading */
      const up = v3.norm(v.up), yaw = st.yaw + st.board, f0: V3 = [Math.sin(yaw), 0, Math.cos(yaw)], left = v3.norm(v3.cross(up, f0)), fwd = v3.cross(left, up), at: V3 = [st.x, st.y, st.z], base = m4.basis(m4.make(), left, up, fwd, at);
      if (crashed && this.crashT < 0) { this.crashT = 0; this.loose = { p: v3.mad(at, up, 0.15), v: [st.vx * 0.85 + left[0] * 1.6, Math.max(1.2, st.vy + 2.2), st.vz * 0.85 + left[2] * 1.6], q: quatOf(base), w: [3 + Math.random() * 5, 2 - Math.random() * 6, 6 + Math.random() * 7] }; }
      if (!crashed) { this.crashT = -1; this.loose = null; } else this.crashT = st.crash?.time ?? this.crashT + dt;

      /* the pose */
      sample(this.rig, this.clips.get('cruise') ?? [...this.clips.values()][0], this.clock, true, this.pose); this.step('cruise', 1, this.clock);
      if (crashed) { this.mixIn('bail', smooth(0, 0.12, this.crashT), this.crashT); }
      else {
        this.mixIn('tuck', this.tuck * (1 - this.arms) * (1 - 0.75 * this.slide)); this.mixIn('carve_heel', this.heel * (1 - 0.45 * this.tuck)); this.mixIn('carve_toe', this.toe * (1 - 0.45 * this.tuck)); this.mixIn('airbrake', this.arms * free);
        this.mixIn('slide_heel', this.slide * smooth(-0.6, 0.6, this.side)); this.mixIn('slide_toe', this.slide * smooth(0.6, -0.6, this.side)); this.mixIn('airbrake', this.air * 0.3); this.mixIn('push', this.push, this.stride * (this.clips.get('push')?.duration ?? 0.9)); this.mixIn('idle', this.still); this.mixIn('cheer', this.cheer);
      }
      this.calm((crashed ? 26 : 13) * dt, snap); forward(this.rig, this.pose, this.w); const B = this.bone, foot = (k: number): V3 => [this.feet[k], this.feet[k + 1] + this.drop, this.feet[k + 2]], turned = (k: number) => quat.norm([this.feet[k + 3], this.feet[k + 4], this.feet[k + 5], this.feet[k + 6]]), toeSlide = this.slide * smooth(0.6, -0.6, this.side), heelSlide = this.slide - toeSlide;

      if (!crashed) {
        // legs take up the road: the hips sink and rise while the feet stay where they are
        const shake = Math.sin(time * 61 + this.rig.n) * 0.0016 * sat(speed / 20), dip = clamp(-0.075 * this.bump - 0.05 * this.air + 0.03 * Math.sin(this.clock * 1.9) * 0.3, -0.13, 0.06 * (1 - this.hand)) + shake; const a = this.rig.parent[B.pelvis], sink = quat.rot(quat.inv(a < 0 ? this.rig.baseQ : rotOf(this.w, a)), [0, dip, 0]); for (let i = 0; i < 3; i++) this.pose.t[B.pelvis * 3 + i] += sink[i];
        const chest = this.facing(B.spine_02); turn(this.rig, this.pose, this.w, B.spine_02, quat.axis(v3.norm(v3.cross([0, 1, 0], chest)), this.bump * 0.05)); forward(this.rig, this.pose, this.w);
        reach(this.rig, this.pose, this.w, B.thigh_l, B.calf_l, B.foot_l, foot(0), turned(0)); reach(this.rig, this.pose, this.w, B.thigh_r, B.calf_r, B.foot_r, foot(7), turned(7)); forward(this.rig, this.pose, this.w);
        if (close) this.limbs.legs(this.pose, this.w, dt, snap || !this.near, 0.05);
        // eyes stay on the road ahead whatever the board does
        this.look = go(this.look, -this.lean * 0.34, 5); const face = this.facing(B.head);
        const turnBy = wrapPi(-st.board + this.look), aim = v3.norm([Math.sin(turnBy), -0.10 + 0.05 * this.tuck, Math.cos(turnBy)]); let d = quat.between(v3.norm(face), aim); const ang = 2 * Math.acos(clamp(Math.abs(d[3]), 0, 1)), most = 1.05 - 0.55 * toeSlide - 0.2 * heelSlide, lim = ang > most ? most / ang : 1, w = lim * (0.92 - 0.47 * toeSlide - 0.2 * heelSlide) * (1 - this.cheer * 0.6) * (1 - this.still * 0.5);
        if (d[3] < 0) d = [-d[0], -d[1], -d[2], -d[3]]; const part = (k: number) => quat.norm([d[0] * k, d[1] * k, d[2] * k, 1 + (d[3] - 1) * k]); turn(this.rig, this.pose, this.w, B.neck_01, part(w * 0.4)); forward(this.rig, this.pose, this.w); turn(this.rig, this.pose, this.w, B.head, part(w * 0.6)); forward(this.rig, this.pose, this.w);
      } else if (close) this.limbs.legs(this.pose, this.w, dt, snap || !this.near, 0.05 - DECK);

      /* the deck tips into the turn, the trucks steer, the body leans a little beyond its pose */
      const tip = clamp(this.lean, -1, 1) * 0.17 * (1 - 0.55 * this.slide), steer = clamp(this.lean, -1, 1) * 0.15 * (1 - this.slide), wob = (st.wobble ?? 0) * Math.sin(time * 38) * 0.05;
      const tilt = m4.mul(m4.make(), base, m4.trs(m4.make(), [0, DECK * 0.55, 0], quat.axis([0, 0, 1], tip + wob), 1)), body = m4.mul(m4.make(), tilt, m4.trs(m4.make(), [0, DECK * 0.45, 0], quat.axis([0, 0, 1], this.lean * 0.10 * (1 - this.slide * 0.7)), 1));
      if (crashed) m4.trs(body, v3.mad(at, up, DECK), quat.mul(quat.axis([0, 1, 0], st.yaw + (st.crash?.spin ?? 0) * Math.min(1.2, this.crashT)), [0, 0, 0, 1]), 1);
      this.root.set(body);
      // a glove on the road, at the height of the road under it
      this.glove = null; if (!crashed) {
        const l = posOf(this.w, B.hand_l), r = posOf(this.w, B.hand_r); if (this.low ? l[1] < r[1] - 0.12 : r[1] < l[1] - 0.12) this.low = 1 - this.low;
        // each hand goes down and comes up by itself, so that a change of hands is no jump
        for (let i = 0; i < 2; i++) { const k = this.down[i] = go(this.down[i], flags & F.HandDown && this.low === i ? 1 : 0, 13); if (k < 0.02) continue; const h = i ? 'r' : 'l', P = m4.point(body, i ? r : l), y = ground(P[0], P[2], st.s) + 0.055, T: V3 = [P[0], mix(P[1], y, k), P[2]]; reach(this.rig, this.pose, this.w, B[`upperarm_${h}`], B[`lowerarm_${h}`], B[`hand_${h}`], m4.point(m4.invert(m4.make(), body), T), rotOf(this.w, B[`hand_${h}`])); forward(this.rig, this.pose, this.w); }
      }
      if (close) {
        // hands stay above the deck and, beside it, above the road, which is not level in the frame of a leaning body
        const along = (i: number) => body[i] * up[0] + body[i + 1] * up[1] + body[i + 2] * up[2], ux = along(0), uy = Math.max(0.3, along(4)), uz = along(8), u0 = along(12) - v3.dot(at, up);
        this.limbs.arms(this.pose, this.w, dt, snap || !this.near, (x, z) => { const road = -(u0 + ux * x + uz * z) / uy; return crashed ? road : mix(Math.max(road, 0), road, smooth(0.12, 0.22, Math.abs(x))); }, crashed ? [0, 0] : [sat(this.down[0] * 1.2), sat(this.down[1] * 1.2)]);
      }
      if (!crashed && this.down[this.low] > 0.02) { const g = m4.point(body, posOf(this.w, this.low ? B.hand_r : B.hand_l)); this.glove = [g[0], g[1] - 0.05, g[2]]; } this.near = close;
      const k = this.was; this.was = this.rows; this.rows = k; skinRows(this.rig, this.w, body, this.rows); this.head = m4.point(body, v3.add(posOf(this.w, B.head), [0, 0.24, 0]));

      /* the board */
      let ride = base; if (this.loose) {
        const o = this.loose; o.v[1] -= 9.81 * dt; o.p = v3.mad(o.p, o.v, dt); const y = ground(o.p[0], o.p[2], st.s) + 0.07; if (o.p[1] < y) { o.p[1] = y; if (o.v[1] < 0) o.v[1] *= -0.38; o.v[0] *= 0.86; o.v[2] *= 0.86; o.w = v3.mul(o.w, 0.72); }
        const l = v3.len(o.w); if (l > 0.02) o.q = quat.norm(quat.mul(quat.axis(v3.mul(o.w, 1 / l), l * dt), o.q)); ride = m4.trs(m4.make(), o.p, o.q, 1); m4.mul(ride, ride.slice(), m4.trs(m4.make(), [0, -0.07, 0], [0, 0, 0, 1], 1));
      }
      this.spin = (this.spin + speed * Math.cos(st.board) / WHEEL * dt) % (Math.PI * 2);
      const deck = this.loose ? ride : m4.mul(m4.make(), base, m4.trs(m4.make(), [0, DECK * 0.55 - Math.cos(tip) * DECK * 0.55, 0], quat.axis([0, 0, 1], tip + wob), 1)); this.part('deck').m.set(deck); this.rear = [];
      for (const [t, sg, ws] of [['truck_front', -1, ['wheel_fl', 'wheel_fr']], ['truck_rear', 1, ['wheel_rl', 'wheel_rr']]] as [string, number, string[]][]) {
        const tp = piv(t), tq = quat.axis([0, 1, 0], this.loose ? 0 : sg * steer), tm = m4.mul(m4.make(), ride, m4.trs(m4.make(), tp, tq, 1)); this.part(t).m.set(tm);
        for (const n of ws) { const p = v3.sub(piv(n), tp); this.part(n).m.set(m4.mul(m4.make(), tm, m4.trs(m4.make(), p, quat.axis([1, 0, 0], this.spin), 1))); if (sg > 0) { const q = m4.point(tm, p); this.rear.push([q[0], q[1] - WHEEL, q[2]]); } }
      }
      if (this.fresh) { this.was.set(this.rows); for (const p of this.parts.values()) p.prev.set(p.m); this.fresh = false; }
    }

    submit(v: RiderView, eye: V3) {
      const [d, lod] = level(v, eye), L = v.look, speed = v.state.speed ?? Math.hypot(v.state.vx, v.state.vz), white = [1, 1, 1], tint: Record<string, number[]> = { shirt: lin(L.shirt), pants: lin(L.pants), helmet: lin(L.helmet), shoes: lin(L.shoes), skin: lin(L.skin), hair: lin(L.hair) };
      scene.addSkinned({ model: this.kit.model, joints: this.rows, prev: this.was, tints: n => tint[Object.keys(tint).find(k => n.toLowerCase().includes(k)) ?? ''] ?? white, flutter: 0.12 + sat(speed / 24) * 1.1, lod, center: [v.state.x, v.state.y + 1, v.state.z] });
      const wheel = lin(L.wheels), far = d > 14 ? 1 : 0; for (const [n, p] of this.parts) scene.add({ model: n === 'deck' ? 'deck' : `board/${n}`, m: p.m, prev: p.prev, tint: n.startsWith('wheel') ? wheel : white, extra: [0, 0, n === 'deck' ? L.board * 0.25 : 0, 0], lod: far });
    }
  }

  const actors = new Map<string, Actor>(); let tick = 0;
  return {
    draw(views, dt, time, eye, ground) {
      tick++; for (const v of views) { let o = actors.get(v.id); if (!o || o.kit !== kits[Math.min(v.look.who, 1, kits.length - 1)]) actors.set(v.id, o = new Actor(Math.min(v.look.who, 1))); if (o.seen < tick - 1) o.fresh = true; o.seen = tick; o.update(v, dt, time, ground, level(v, eye)[1] < 2); o.submit(v, eye); }
      for (const [id, o] of actors) if (o.seen < tick - 600) actors.delete(id);
    },
    head: id => actors.get(id)?.head ?? null, glove: id => actors.get(id)?.glove ?? null, wheels: id => actors.get(id)?.rear ?? null, jump(id) { const o = actors.get(id); if (o) o.fresh = true; }, settle() { tick += 2; },
  };
}
function quatOf(m: Mat4): Quat {
  const t = m[0] + m[5] + m[10]; if (t > 0) { const s = Math.sqrt(t + 1) * 2; return [(m[6] - m[9]) / s, (m[8] - m[2]) / s, (m[1] - m[4]) / s, s / 4]; }
  if (m[0] > m[5] && m[0] > m[10]) { const s = Math.sqrt(1 + m[0] - m[5] - m[10]) * 2; return [s / 4, (m[4] + m[1]) / s, (m[8] + m[2]) / s, (m[6] - m[9]) / s]; }
  if (m[5] > m[10]) { const s = Math.sqrt(1 + m[5] - m[0] - m[10]) * 2; return [(m[4] + m[1]) / s, s / 4, (m[9] + m[6]) / s, (m[8] - m[2]) / s]; }
  const s = Math.sqrt(1 + m[10] - m[0] - m[5]) * 2; return [(m[8] + m[2]) / s, (m[9] + m[6]) / s, s / 4, (m[1] - m[4]) / s];
}
