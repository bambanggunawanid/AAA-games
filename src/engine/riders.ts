/** Riders, what they ride and what they carry: chooses and blends the recorded poses, keeps feet on the deck and gloves on the road, and hands the result to the scene. */
import { type Appearance, type RiderNetState, RiderFlags as F } from '../net/types.ts';
import type { CarView, RiderState } from '../game/types.ts';
import { type Ball, type Plan, makePlan } from '../game/body.ts';
import type { Down, Figure } from '../game/fallen.ts';
import { Gear, type GearId, CHARACTERS, characterOf, gearFor } from '../game/roster.ts';
import { LONG, into, look, wall } from '../game/manners.ts';
import type { Shared } from './engine.ts';
import type { Gltf } from './files.ts';
import { type Link, createLink, measureInPieces } from './parts.ts';
import { type Body, type Clip, type Pose, type Rig, type Upper, type Wall, type World, below, blend, bodyInPieces, forward, makeLimbs, makePose, makeRig, makeWorld, nearBones, overlay, posOf, reach, readClips, rotOf, sample, skinRows, turn, upper } from './skeleton.ts';
import { type Mat4, type Quat, type V3, clamp, damp, m4, mix, quat, sat, smooth, v3, whole, wrapPi } from './math.ts';

export interface RiderView { id: string; look: Appearance; state: RiderNetState & Partial<RiderState>; up: V3; hero?: boolean; /** The body that falls, while he is down: he is drawn as it lies. */ body?: Down | null }
/** A place in the world and the way it points. */
export interface Beam { p: V3; d: V3 }
export interface Riders {
  /** Measures characters that have arrived, for about `ms` at a time: those somebody wears, and with `all` the others, too. False when there is nothing left to do. */
  prepare(ms?: number, all?: boolean): boolean;
  /** `cars`: those on the road, arms fold when one comes too near. `seen`: whether a ball at this place can be in the picture. With it only the hero gets a new pose every time, everybody else as often as one can see it. */
  draw(views: RiderView[], dt: number, time: number, eye: V3, ground: (x: number, z: number, s: number) => number, cars?: readonly CarView[], seen?: (x: number, y: number, z: number, r: number) => boolean): void;
  /** Top of the helmet, the gloves and the wheels that leave marks (the two rear ones, or one of each shoe) of a rider drawn in the last frame. */
  head(id: string): V3 | null; glove(id: string): V3 | null; wheels(id: string): V3[] | null;
  /** Mouths of the jets, front opening of the launcher, the drone, the head lamp and the glowing places below a hoverboard, as drawn in the last frame; null when there is none. */
  jets(id: string): Beam[] | null; muzzle(id: string): V3 | null; drone(id: string): V3 | null; lamp(id: string): Beam | null; hover(id: string): V3[] | null;
  /** How somebody is drawn right now, for a fall that begins in this very pose; null when he is not in the picture. The next call writes over it. */
  figure(id: string): Figure | null;
  /** Launcher at the shoulder or on the back. Counts only while the flag Armed is set. */
  aim(id: string, on: boolean): void;
  /** Plays something once: fire, shove_l, shove_r, cast, signal with the upper body, stomp with the whole of it; 'zap' kicks the drone. Unknown names do nothing. */
  play(id: string, clip: string): void;
  /** The previous pose is not a neighbour of the next one (respawn, cut). */
  jump(id: string): void;
  /** Everybody takes the pose of the moment at once. For pictures after a leap in time. */
  settle(): void;
  /** Ends whatever gesture is going on. */
  rest(): void;
}
const lin = (c: number): number[] => [c >> 16 & 255, c >> 8 & 255, c & 255].map(x => { x /= 255; return x <= 0.04045 ? x / 12.92 : ((x + 0.055) / 1.055) ** 2.4; });
/** Where the drone hangs: to the left of its rider, above and a little ahead, out of the way of the camera behind both. */
const FLY: V3 = [0.85, 2.2, 0.5];
const ONCE = new Set(['bail', 'stomp', 'fire', 'shove_l', 'shove_r', 'cast', 'signal']), WHITE = [1, 1, 1], ONE: Quat = [0, 0, 0, 1], X: V3 = [1, 0, 0], Y: V3 = [0, 1, 0], Z: V3 = [0, 0, 1];
/** The nearest older clip for one that the file does not have. */
const LIKE: Record<string, string> = { sk_glide: 'cruise', sk_stride: 'push', sk_tuck: 'tuck', sk_carve_l: 'carve_heel', sk_carve_r: 'carve_toe', sk_stop_l: 'slide_heel', sk_stop_r: 'slide_toe', sk_brake: 'airbrake', sk_idle: 'idle', hv_cruise: 'cruise', hv_tuck: 'tuck', hv_drift: 'slide_heel', leap: 'airbrake', struck: 'airbrake', stomp: 'tuck' };
/** Height of the soles above the road on wheel shoes and on a hoverboard; the ground beside the board in the clips that stand there; how far beside. */
const SHOES = 0.095, HOVER = 0.34, BESIDE = 0.11, ASIDE = 0.48;
/** How far the feet are turned across in the hockey stop, and how far the riding stance on a board looks sideways. */
const ACROSS = 1.396, SIDEWAYS = 1.1;
/** From the wrist of the right hand to the origin of the launcher, in the axes of the launcher: the middle of the closed hand and from there up to the tube (art/blender/rider_poses2.py, grip_frame). */
const GRIP: V3 = [0.0377, 0.0514, 0.0814];
/** The launcher as balls in its own frame, for somebody who falls on it: tube, sight and both grips. */
const TUBE: readonly (readonly [number, number, number, number])[] = [[0, 0.085, -0.43, 0.068], [0, 0.08, -0.2, 0.068], [0, 0.09, 0.08, 0.08], [0, 0.088, 0.38, 0.072], [0, -0.055, 0, 0.037], [-0.02, -0.05, 0.3, 0.037]];

/** Ankles of both feet through a clip: position and orientation, left then right, 14 numbers a sample. */
interface Steps { n: number; data: Float32Array }
function footsteps(c: Clip, rig: Rig): Steps {
  const o = makePose(rig), w = makeWorld(rig), feet = ['foot_l', 'foot_r'].map(n => rig.at.get(n) ?? 0), n = Math.max(2, Math.round(c.duration * 30) + 1), data = new Float32Array(n * 14);
  for (let i = 0; i < n; i++) { sample(rig, c, c.duration * i / (n - 1), false, o); forward(rig, o, w); feet.forEach((f, k) => { data.set([...posOf(w, f), ...rotOf(w, f)], i * 14 + k * 7); }); } return { n, data };
}

const BONES = ['pelvis', 'spine_01', 'spine_02', 'spine_03', 'neck_01', 'head', 'thigh_l', 'calf_l', 'foot_l', 'thigh_r', 'calf_r', 'foot_r', 'upperarm_l', 'lowerarm_l', 'hand_l', 'upperarm_r', 'lowerarm_r', 'hand_r'];
/** A body with everything measured on it once. */
interface Kit {
  model: string; rig: Rig; body: Body; bone: Record<string, number>; upper: Upper; arm: number[][]; arms: Float32Array; top: number;
  /** Bones that hang on the neck, on the head and on each thigh: where only those have turned, only they are worked out anew. */
  neck: number[]; head: number[]; leg: number[][];
  clip(name: string): Clip | null;
  /** Frames in the space of a bone: head lamp on the brow (head), launcher across the back (spine_03), wheel frames below the soles (feet). */
  lamp(): Mat4; pack(): Mat4; sole: Mat4[];
  /** Measures for a fall, with what he wears besides his clothes: wheel shoes, a launcher on the back, a lamp on the brow. */
  plan(shoes: boolean, armed: boolean, lamp: boolean): Plan;
  /** Launcher in the right hand and the left hand on its front grip, from the aim clip. */
  hold(): { gun: Quat; left: V3; turn: Quat } | null;
}
/** Triangles of the drawn mesh, for finding places on it. */
function* corners(src: Gltf, skip: RegExp): Generator<[Float32Array, number, number, number]> {
  const node = src.nodes.find(n => n.skin >= 0 && n.mesh >= 0 && n.name.endsWith('LOD1')) ?? src.nodes.find(n => n.skin >= 0 && n.mesh >= 0);
  for (const p of src.meshes[node?.mesh ?? -1]?.prims ?? []) { if (skip.test(src.materials[p.material]?.name ?? '')) continue; const P = p.attrs.POSITION.data as Float32Array; for (let i = 0; i + 2 < p.indices.length; i += 3) yield [P, p.indices[i] * 3, p.indices[i + 1] * 3, p.indices[i + 2] * 3]; }
}
/** Where a lamp sits on the front of the head: from the crown down to the first spot that looks forward. */
export const browOf = (src: Gltf, rig: Rig): V3 => whole(browInPieces(src, rig));
function* browInPieces(src: Gltf, rig: Rig): Generator<void, V3> {
  const j = (rig.at.get('head') ?? 0) * 3, low = rig.restP[j + 1], near: number[][] = []; let top = low + 0.1, k = 0;
  for (const [P, a, b, c] of corners(src, /glass|eye|hair/)) { if (++k % 2000 === 0) yield; if (Math.max(P[a + 1], P[b + 1], P[c + 1]) < low + 0.03 || Math.min(Math.abs(P[a]), Math.abs(P[b]), Math.abs(P[c])) > 0.05) continue; near.push([a, b, c].flatMap(k => [P[k], P[k + 1], P[k + 2]])); top = Math.max(top, P[a + 1], P[b + 1], P[c + 1]); }
  const hit = (x: number, y: number): [number, number] => {
    let z = -9, n = 0; for (const t of near) {
      const ux = t[3] - t[0], uy = t[4] - t[1], vx = t[6] - t[0], vy = t[7] - t[1], d = ux * vy - uy * vx; if (Math.abs(d) < 1e-9) continue; const px = x - t[0], py = y - t[1], f = (px * vy - py * vx) / d, g = (ux * py - uy * px) / d; if (f < 0 || g < 0 || f + g > 1) continue;
      const uz = t[5] - t[2], vz = t[8] - t[2], at = t[2] + uz * f + vz * g; if (at > z) { z = at; n = Math.abs(d) / Math.hypot(uy * vz - uz * vy, uz * vx - ux * vz, d); } } return [z, n];
  };
  let best: V3 = [0, low + 0.12, rig.restP[j + 2] + 0.1], most = -1;
  for (let y = top - 0.01; y > low + 0.03; y -= 0.004) { yield; const r = [-0.014, 0.001, 0.014].map(x => hit(x, y)), n = Math.min(...r.map(q => q[1])), z = Math.max(...r.map(q => q[0])); if (z < -8 || r.some(q => q[0] < z - 0.012)) continue; if (n > most) { most = n; best = [0, y, z - 0.004]; } if (n > 0.86) break; }
  // goggles pushed up on the brow: the lamp sits on the helmet right above them
  let low1 = 9, high1 = -9; for (const p of src.meshes[src.nodes.find(n => n.mesh >= 0 && /_LOD0$/.test(n.name))?.mesh ?? 0]?.prims ?? []) if (/glass/.test(src.materials[p.material]?.name ?? '')) { const P = p.attrs.POSITION.data; for (let i = 0; i < P.length; i += 3) if (Math.abs(P[i]) < 0.03 && P[i + 2] > best[2] - 0.01) { low1 = Math.min(low1, P[i + 1]); high1 = Math.max(high1, P[i + 1]); } }
  if (low1 < best[1] + 0.02 && high1 > best[1] - 0.02) for (let y = high1 + 0.018; y > high1; y -= 0.004) { const z = hit(0.001, y)[0]; if (z > -8) return [0, y, z - 0.012]; }
  return best;
}
/** Launcher lying across the back, barrel over the left shoulder, its flat side to the shirt. */
export const packOf = (src: Gltf, rig: Rig): Mat4 => whole(packInPieces(src, rig));
function* packInPieces(src: Gltf, rig: Rig): Generator<void, Mat4> {
  const y = (n: string) => rig.restP[(rig.at.get(n) ?? 0) * 3 + 1], h = mix(y('spine_03'), y('neck_01'), 0.42); let back = -0.12, i = 0;
  for (const [P, a, b, c] of corners(src, /^$/)) { if (++i % 2000 === 0) yield; for (const k of [a, b, c]) if (Math.abs(P[k]) < 0.15 && Math.abs(P[k + 1] - h) < 0.16 && P[k + 2] < back) back = P[k + 2]; }
  const z: V3 = v3.norm([0.62, 0.78, 0]), x: V3 = [0, 0, -1], o = m4.basis(m4.make(), x, v3.cross(z, x), z, [0, 0, 0]), at = m4.point(o, [0, 0.085, -0.03]); o[12] = -at[0]; o[13] = h - at[1]; o[14] = back - 0.062; return o;
}

const DYED = ['shirt', 'pants', 'helmet', 'shoes', 'skin', 'hair'] as const, TRUCKS = [['truck_front', 'board/truck_front', -1, [['wheel_fl', 'board/wheel_fl'], ['wheel_fr', 'board/wheel_fr']]], ['truck_rear', 'board/truck_rear', 1, [['wheel_rl', 'board/wheel_rl'], ['wheel_rr', 'board/wheel_rr']]]] as const;
interface Part { model: string; m: Mat4; prev: Mat4; tick: number; tint: number[]; extra?: number[]; lod: number; shadow: boolean }
const MIX = { tuck: 0, heel: 0, toe: 0, slide: 0, side: 0, arms: 0, push: 0, air: 0, still: 0, cheer: 0, bump: 0, lean: 0, hand: 0, look: 0, leap: 0, struck: 0, gun: 0, strap: 0, high: 0 };

/** `atOnce`: characters are measured when they are first drawn, for tests and still pictures; otherwise `prepare` does it in small pieces and a stand-in rides until then. */
export function createRiders(s: Shared, atOnce = false): Riders | null {
  const { lib, scene } = s, a = lib.gltf.get('rider_a'); if (!a?.skins.length) return null;
  // the motion comes in a file of its own and is matched to each body by bone names
  const rigA = makeRig(a), motion = lib.gltf.get('rider_anim'), src = motion?.animations.length && motion.skins.length ? motion : a, own = src === a ? rigA : makeRig(src), names = new Set(src.animations.map(c => c.name)), steps = new Map<string, Steps>();
  const real = (n: string): string => (names.has(n) || !LIKE[n] ? n : LIKE[n]), WALKS = names.has('sk_stop_l') ? ACROSS : 0;
  const pivots = new Map<string, V3>(), piv = (n: string): V3 => { let p = pivots.get(n); if (!p) pivots.set(n, p = lib.models.get(`board/${n}`)?.pivot ?? [0, 0, 0]); return p; };
  const DECK = lib.gltf.get('board')?.nodes.find(n => n.name === 'mount')?.t[1] ?? 0.118, WHEEL = 0.036;
  /** An empty in a model file, or where the contract puts it when the file keeps no nodes. */
  const spot = (file: string, node: string, or: V3): V3 => (lib.gltf.get(file)?.nodes.find(n => n.name === node)?.t as V3 | undefined) ?? or, has = (file: string, model: string) => (s.need?.(file) ?? true) && lib.models.has(model);
  const stepsOf = (n: string): Steps | null => { let f = steps.get(n); if (!f) { const c = readClips(src, own, own, n).get(n); if (!c) return null; steps.set(n, f = footsteps(c, own)); } return f; };

  const kits = new Map<string, Kit | null>(), making = new Map<string, Generator<void, Kit | null>>();
  function* kitFrom(model: string, file: Gltf): Generator<void, Kit | null> {
    const rig = makeRig(file), bone = Object.fromEntries(BONES.map(n => [n, rig.at.get(n) ?? -1])); if (BONES.some(n => bone[n] < 0)) { console.warn(`${model} has no skeleton that can ride`); return null; }
    const armBones = new Set(['l', 'r'].flatMap(k => below(rig, rig.at.get(`clavicle_${k}`) ?? bone[`upperarm_${k}`]))), clips = new Map<string, Clip | null>(), rest: World = { p: rig.restP, q: rig.restQ }, on = (j: number, m: Mat4) => m4.mul(m4.make(), m4.invert(m4.make(), m4.trs(m4.make(), posOf(rest, j), rotOf(rest, j), 1)), m); let lamp: Mat4 | null = null, pack: Mat4 | null = null, hold: ReturnType<Kit['hold']> | undefined; const plans = new Map<number, Plan>();
    let brow: V3 | null = null, strap: Mat4 | null = null; const browAt = () => brow ??= browOf(file, rig), strapAt = () => strap ??= packOf(file, rig);          // both are searched on the mesh, which takes a while
    const planFor = (shoes: boolean, armed: boolean, lit: boolean): Plan => {
      const key = (shoes ? 1 : 0) | (armed ? 2 : 0) | (lit ? 4 : 0); let p = plans.get(key); if (p) return p; if (key < 2) { plans.set(key, p = makePlan({ ...size, skates: shoes ? SHOES : 0 })); return p; }
      const q = planFor(shoes, false, false), more: Ball[] = []; if (armed) { const m = strapAt(); for (const [x, y, z, r] of TUBE) more.push({ part: 1, at: m4.point(m, [x, y, z]), r, on: 'spine_03' }); } if (lit) more.push({ part: 2, at: v3.add(browAt(), [0, 0, 0.018]), r: 0.03, on: 'head' });
      plans.set(key, p = { ...q, balls: [...q.balls, ...more] }); return p;
    };
    const clip = (n: string) => { let c = clips.get(n); if (c === undefined) clips.set(n, c = readClips(src, rig, own, n).get(n) ?? null); return c; }; let top = 0, n = 0; yield; for (const [P, i, j, k] of corners(file, /^$/)) { top = Math.max(top, P[i + 1], P[j + 1], P[k + 1]); if (++n % 4000 === 0) yield; }
    yield; const near = yield* nearBones(file, rig), body = yield* bodyInPieces(rig, near), size = yield* measureInPieces(rig, near); yield; const kit: Kit = {
      model, rig, bone, clip, body, upper: upper(rig, bone.spine_02, bone.spine_01), arm: ['l', 'r'].map(k => below(rig, bone[`upperarm_${k}`])), neck: below(rig, bone.neck_01), head: below(rig, bone.head), leg: ['l', 'r'].map(k => below(rig, bone[`thigh_${k}`])), top: top - rig.restP[bone.head * 3 + 1] + 0.06, arms: Float32Array.from({ length: rig.n }, (_, j) => (armBones.has(j) ? 1 : 0)),
      sole: ['foot_l', 'foot_r'].map(n => { const p = posOf(rest, bone[n]); return on(bone[n], m4.trs(m4.make(), [p[0], 0, p[2]], ONE, 1)); }),
      plan: planFor, lamp: () => lamp ??= on(bone.head, m4.trs(m4.make(), browAt(), ONE, 1)), pack: () => pack ??= on(bone.spine_03, strapAt()),
      hold() { if (hold !== undefined) return hold; const c = clip('aim'); if (!c) return hold = null; const o = makePose(rig), w = makeWorld(rig); sample(rig, c, 0, true, o); forward(rig, o, w); return hold = { gun: quat.inv(rotOf(w, bone.hand_r)), left: v3.sub(posOf(w, bone.hand_l), v3.add(posOf(w, bone.hand_r), GRIP)), turn: rotOf(w, bone.hand_l) }; },
    };
    // what else would be measured in the middle of a ride
    brow = yield* browInPieces(file, rig); kit.lamp(); yield; strap = yield* packInPieces(file, rig); kit.pack(); yield; planFor(false, false, false); yield; planFor(true, false, false); yield; for (let k = 2; k < 8; k++) { planFor(!!(k & 1), !!(k & 2), !!(k & 4)); yield; } kit.hold(); for (const c of ['sk_glide', 'hv_cruise', 'cruise', 'tuck', 'sk_tuck', 'hv_tuck', 'carve_heel', 'carve_toe', 'sk_carve_l', 'sk_carve_r', 'airbrake']) { yield; const m = real(c); if (clip(m)) stepsOf(m); }
    return kit;
  }
  /** The body of a character; one that is still on its way is stood in for by one of the first two. */
  const known = (model: string, now = atOnce): Kit | null => {
    const k = kits.get(model); if (k !== undefined) return k; let it = making.get(model);
    if (!it) { const f = (s.need?.(model) ?? true) ? lib.gltf.get(model) : undefined; if (!f?.skins.length) return null; making.set(model, it = kitFrom(model, f)); }
    if (!now) return null; for (;;) { const r = it.next(); if (r.done) { making.delete(model); kits.set(model, r.value); return r.value; } }
  };
  const kitOf = (who: number): Kit => known(characterOf(who).model) ?? (who & 1 ? known('rider_b') : null) ?? known('rider_a')!; if (!known('rider_a', true)?.clip('cruise')) return null; known('rider_b', true);

  // a whole field stands close together at the start: the light way draws only the own rider at full detail
  const [near0, near1] = s.quality?.lite ? [2.5, 13] : [7, 22];
  const level = (v: RiderView, eye: V3): [number, number] => { const d = v3.len(v3.sub([v.state.x, v.state.y, v.state.z], eye)); return [d, v.hero || d < near0 ? 0 : d < near1 ? 1 : 2]; };
  /** Seconds between two poses of somebody who is `d` metres away. Beside or behind the camera only his shadow can be seen, and nobody looks at its hands. */
  const UNSEEN = 1 / 8, often = (d: number, there: boolean): number => (!there ? UNSEEN : d < 14 ? 1 / 30 : d < 40 ? 1 / 16 : 1 / 10);
  const aiming = new Set<string>(); let tick = 0, traffic: readonly CarView[] = [];
  /** The car that somebody at p has beside him, or will have in a moment. Right in front of one nobody folds his arms to the side. */
  const carAt = (p: V3): CarView | null => { for (const c of traffic) { if (Math.abs(c.x - p[0]) + Math.abs(c.z - p[2]) > 14) continue; look(c); const q = into(p[0], p[1], p[2]); if (Math.abs(q.x) < 2.8 && Math.abs(q.z) < LONG + 5 && q.y < 2.2 && (Math.abs(q.z) < LONG || Math.abs(q.x) > 0.8)) return c; } return null; };

  class Actor {
    rig: Rig; pose: Pose; tmp: Pose; w: World; over: World; rows: Float32Array; was: Float32Array; seen = 0; fresh = true; near = false;
    /** Eased weights. */
    e = { ...MIX }; crashT = -1; stride = 0; leg = 0; clock = Math.random() * 10; spin = 0; low = 0; down = [0, 0];
    /** Where the ankles belong now, blended in the frame of the deck so that they never drift. */
    feet = new Float32Array(14); drop: number; limbs; armed: number[]; held = new Float32Array(24); acts: { name: string; t: number }[] = []; grip: Quat = ONE; busy = 0;
    style: string; styled: boolean; parts = new Map<string, Part>(); drawn: Part[] = []; head: V3 = [0, 0, 0]; glove: V3 | null = null; rear: V3[] = []; jets: Beam[] | null = null; muzzle: V3 | null = null; lamp: Beam | null = null; hover: V3[] | null = null;
    loose: { p: V3; v: V3; q: Quat; w: V3 } | null = null; at: V3 | null = null;
    /** The matrices he and what he rides were drawn with last, and the way he went; the body that falls and what ties his bones to it; where the launcher hung on his chest when it began. */
    /** The bones as they are drawn. For the hero that is `w`, the pose just worked out. The others get a new one only every `every` seconds, and go over into it from `from` until the next one is due. */
    d: World; from: World | null = null; soft: World | null = null; owe = 0; gone = 1;
    root: Mat4 | null = null; deck: Mat4 | null = null; yaw = 0; falls: Down | null = null; link: Link | null = null; plan: Plan | null = null; slung: { p: V3; q: Quat } | null = null; rolls = 0; packed = false; lit = false; pace = 0; fly: { p: V3; at: V3; yaw: number; kick: number } | null = null; bone: Record<string, number>;
    constructor(readonly kit: Kit, readonly gear: GearId, readonly who: number) {
      const r = this.rig = kit.rig; this.pose = makePose(r); this.tmp = makePose(r); this.d = this.w = makeWorld(r); this.over = makeWorld(r); this.rows = new Float32Array(r.n * 12); this.was = this.rows.slice(); this.limbs = makeLimbs(r, kit.body); this.bone = kit.bone;
      this.drop = r.restP[this.bone.foot_l * 3 + 1] - own.restP[(own.at.get('foot_l') ?? 0) * 3 + 1]; this.armed = BONES.slice(12).map(n => this.bone[n]); this.style = `style_${who}`; this.styled = names.has(this.style);
    }
    /** Something else of this rider for this frame. What was not there a moment ago does not smear. */
    put(key: string, model: string, m: Mat4, lod = 0, tint = WHITE, extra?: number[], shadow = true) {
      let e = this.parts.get(key); const known = e && e.tick === tick - 1 && e.model === model && !this.fresh; if (!e) this.parts.set(key, e = { model, m: m4.make(), prev: m4.make(), tick: 0, tint, lod, shadow }); if (known) { const k = e.prev; e.prev = e.m; e.m = k; } else e.prev.set(m);
      e.m.set(m); e.model = model; e.tick = tick; e.tint = tint; e.extra = extra; e.lod = lod; e.shadow = shadow; this.drawn.push(e);
    }
    mixIn(name: string, w: number, t = this.clock) { if (w < 0.002) return; name = real(name); const c = this.kit.clip(name); if (!c) return; sample(this.rig, c, t, !ONCE.has(name), this.tmp); blend(this.pose, this.tmp, Math.min(1, w)); this.step(name, Math.min(1, w), t, c); }
    step(name: string, w: number, t: number, c: Clip) {
      const f = stepsOf(name); if (!f) return; const u = ONCE.has(name) ? clamp(t, 0, c.duration) : ((t % c.duration) + c.duration) % c.duration, x = u / (c.duration || 1) * (f.n - 1), i = Math.min(x | 0, f.n - 2), k = x - i, o = this.feet;
      for (let a = 0; a < 14; a += 7) { let d = 0; for (let b = 3; b < 7; b++) d += f.data[i * 14 + a + b] * o[a + b]; const g = d < 0 ? -1 : 1; for (let b = 0; b < 7; b++) { const v = f.data[i * 14 + a + b] * (1 - k) + f.data[(i + 1) * 14 + a + b] * k; o[a + b] += ((b > 2 ? v * g : v) - o[a + b]) * w; } }
    }
    /** The upper body of a clip over whatever the legs do; it faces where it was recorded to face, turned by `by`. */
    cover(name: string, w: number, t: number, by: Quat) {
      const c = w < 0.002 ? null : this.kit.clip(name); if (!c) return; w = Math.min(1, w); sample(this.rig, c, t, !ONCE.has(name), this.tmp); forward(this.rig, this.tmp, this.over); if (name === 'aim' || name === 'fire') this.grip = quat.nlerp(this.grip, quat.mul(by, rotOf(this.over, this.bone.hand_r)), w); overlay(this.rig, this.kit.upper, this.pose, this.tmp, w, by, this.over);
    }

    /** Where two poses lie half a turn apart a blend changes its way round from one frame to the next; an arm takes the time an arm needs. */
    calm(most: number, snap: boolean) {
      const r = this.pose.r, h = this.held; this.armed.forEach((j, i) => { const a = i * 4, b = j * 4; if (!snap) { let d = 0; for (let k = 0; k < 4; k++) d += h[a + k] * r[b + k]; const angle = 2 * Math.acos(Math.min(1, Math.abs(d))); if (angle > most) r.set(quat.nlerp(h.subarray(a, a + 4), r.subarray(b, b + 4), most / angle), b); } for (let k = 0; k < 4; k++) h[a + k] = r[b + k]; });
    }

    /** Where the front of a bone points now; everybody faces +Z at rest. */
    facing(j: number): V3 { const o = j * 4, r = this.rig.restQ; return v3.norm(quat.rot(rotOf(this.w, j), quat.rot(quat.inv([r[o], r[o + 1], r[o + 2], r[o + 3]]), Z))); }
    /** World matrix of something fixed to a bone. */
    on(body: Mat4, j: number, m: Mat4): Mat4 { const o = m4.trs(m4.make(), posOf(this.d, j), rotOf(this.d, j), 1); m4.mul(o, o.slice(), m); return m4.mul(m4.make(), body, o); }

    /** Ties the bones to a body as they were drawn last. */
    tie(): Figure | null {
      if (!this.root) return null; const plan = this.kit.plan(this.gear === Gear.Shoes, this.packed, this.lit); if (this.plan !== plan) { this.plan = plan; this.link = createLink(this.rig, plan); }
      const { at, balls } = this.link!.start(this.d, this.root, this.deck ?? undefined), [x, y, z] = this.at ?? [0, 0, 0]; return { plan, at, balls, x, y, z, yaw: this.yaw };
    }
    /** He falls: every bone rides on its part of the body, and the board goes its own way. */
    tumble(v: RiderView, o: Down, dt: number, time: number, away: number) {
      const st = v.state, armed = (st.flags & F.Armed) !== 0; this.clock += dt * 0.8; this.drawn = [];
      if (this.falls !== o) {
        if (!this.root) { const c = this.kit.clip(real(this.gear === Gear.Shoes ? 'sk_glide' : this.gear === Gear.Hover ? 'hv_cruise' : 'cruise')); if (c) sample(this.rig, c, 0, true, this.pose); forward(this.rig, this.pose, this.w); this.root = m4.trs(m4.make(), [st.x, st.y + DECK, st.z], quat.axis(Y, st.yaw), 1); }
        this.falls = o; this.tie(); const gun = this.parts.get('launcher'); this.slung = null; this.rolls = v3.len([st.vx, st.vy, st.vz]);
        if (armed && gun && gun.tick === tick - 1 && this.e.gun > 0.05) { const m = m4.mul(m4.make(), m4.invert(m4.make(), this.on(this.root, this.bone.spine_03, m4.make())), gun.m); this.slung = { p: [m[12], m[13], m[14]], q: quat.fromMat(m) }; }
      }
      const { p } = o.pose, at: V3 = [p[0], p[1], p[2]], root = m4.trs(m4.make(), at, ONE, 1); this.d = this.w; this.link!.bones(o.pose, at, this.w); this.root = root; this.yaw = st.yaw; this.e.gun = 0; this.glove = null; this.near = false; this.crashT = o.fall.age; this.rolls *= Math.exp(-0.9 * dt);
      this.carry(v, root, dt, time, away, armed); this.wear(root); if (this.gear === Gear.Shoes) this.skates(root, away); else this.board(v, root, root, 0, 0, dt, this.rolls, () => 0, away, this.link!.board(o.pose, [0, 0, 0], m4.make()));
    }
    /** Skin and helmet follow the bones. */
    wear(root: Mat4) { const k = this.was; this.was = this.rows; this.rows = k; skinRows(this.rig, this.d, root, this.rows); this.head = m4.point(root, v3.add(posOf(this.d, this.bone.head), [0, this.kit.top, 0])); }

    /** `every`: seconds between two poses, 0 = one in every picture. What he stands on, leans and rolls goes on in every picture anyway. */
    update(v: RiderView, dt: number, time: number, ground: (x: number, z: number, s: number) => number, away: number, close: boolean, every = 0) {
      if (v.body) { this.tumble(v, v.body, dt, time, away); if (this.fresh) { this.was.set(this.rows); this.fresh = false; } return; }
      if (this.falls) { this.falls = null; this.slung = null; this.fresh = true; }                  // on his feet again
      this.owe += dt; const anew = this.fresh || !every || this.owe >= every - dt * 0.49, step = this.owe; if (anew) this.owe = 0;
      const st = v.state, flags = st.flags, e = this.e, { gear } = this, speed = st.speed ?? Math.hypot(st.vx, st.vy, st.vz), snap = this.fresh, go = (x: number, to: number, rate: number) => (snap ? to : damp(x, to, rate, dt)), late = (x: number, to: number, rate: number) => (snap ? to : damp(x, to, rate, step)), crashed = (flags & F.Crashed) !== 0, shoes = gear === Gear.Shoes, hover = gear === Gear.Hover;
      this.clock += dt * (0.8 + 0.4 * sat(speed / 25)); this.drawn = []; const slid = sat(st.slide), dir = Math.abs(st.board) > 0.12 ? Math.sign(st.board) : -Math.sign(st.lean || 1);
      e.lean = go(e.lean, st.lean, 14); e.tuck = go(e.tuck, sat(st.crouch), 12); e.slide = go(e.slide, slid, 11); e.side = go(e.side, slid > 0.05 ? dir : e.side, 14); const free = 1 - e.slide;
      e.heel = Math.max(0, -e.lean) * free; e.toe = Math.max(0, e.lean) * free; const pushing = (flags & F.Pushing) !== 0; e.push = go(e.push, pushing ? 1 : 0, 9); e.arms = go(e.arms, st.brake ?? (flags & F.Braking ? 1 : 0), 7); e.air = go(e.air, flags & F.Airborne ? 1 : 0, 9);
      e.still = go(e.still, speed < 0.35 && !pushing && !crashed ? 1 : 0, 4); e.cheer = go(e.cheer, flags & F.Finished && speed < 7 ? 1 : 0, 3); e.bump = go(e.bump, st.bump ?? 0, 22); e.hand = go(e.hand, flags & F.HandDown ? 1 : 0, 13);
      const leaping = (flags & (F.Airborne | F.Skill)) === (F.Airborne | F.Skill) && characterOf(this.who).skill === 'leap'; e.leap = go(e.leap, leaping ? 1 : 0, 10); e.struck = go(e.struck, flags & F.Struck ? 1 : 0, 12);
      if (pushing) { const was = this.stride; this.stride = st.push !== undefined && st.push >= 0 ? st.push : (was + dt / (shoes ? 0.62 : 0.9)) % 1; if (this.stride < was - 0.4) this.leg = 1 - this.leg; }
      for (const o of this.acts) o.t += dt; const lasts = (n: string) => this.kit.clip(real(n))?.duration ?? 0; if (this.acts.length) this.acts = this.acts.filter(o => o.t < lasts(o.name)); const act = (n: string) => this.acts.find(o => o.name === n), shot = act('fire'), stomp = act('stomp'), during = (o: { name: string; t: number }) => smooth(0, 0.08, o.t) * smooth(0, 0.13, lasts(o.name) - o.t);
      // the launcher stays until the last rocket has left it and the arms are down again
      const armed = (flags & F.Armed) !== 0 || (!crashed && (!!shot || e.gun > 0.02)); e.gun = go(e.gun, armed && names.has('aim') && !crashed && (aiming.has(v.id) || shot) && has('gear', 'launcher') ? 1 : 0, shot ? 17 : 13);

      /* the frame the board stands in: up from the road, forward from the heading. Shoes go across by their clip, and what was recorded sideways on a board looks ahead on them */
      const stop = shoes ? smooth(0, 0.25, e.slide) * sat(Math.abs(st.board) / ACROSS) : 0, slam = stomp && !crashed ? during(stomp) : 0, askew = shoes && !crashed ? (names.has('sk_glide') ? Math.max(e.leap, e.struck, slam) : 1) * SIDEWAYS : 0, skew = st.board * (1 - (WALKS && stop && !crashed ? stop * ACROSS / Math.max(0.01, Math.abs(st.board)) : 0)) + askew;
      const up = v3.norm(v.up), yaw = st.yaw + skew, f0: V3 = [Math.sin(yaw), 0, Math.cos(yaw)], left = v3.norm(v3.cross(up, f0)), fwd = v3.cross(left, up), at: V3 = [st.x, st.y, st.z], base = m4.basis(m4.make(), left, up, fwd, at);
      const car = !anew || crashed || away > 60 ? null : carAt(at); close ||= car !== null;
      const beside = this.styled || !shoes ? e.still : 0; e.high = go(e.high, crashed ? DECK : mix(shoes ? SHOES : hover ? HOVER : DECK, shoes ? SHOES + BESIDE : hover ? BESIDE : DECK, beside), 11); const mid = hover ? 0.28 : 0.07;
      if (crashed && this.crashT < 0) { this.crashT = 0; const in_ = ((st as { d?: number }).d ?? 1) < 0 ? -2 : 2; this.loose = shoes ? null : { p: v3.mad(at, up, mid), v: [st.vx * 1.14 + left[0] * in_, st.vy + 0.8, st.vz * 1.14 + left[2] * in_], q: quatOf(base), w: [3 + Math.random() * 5, 2 - Math.random() * 6, 6 + Math.random() * 7] }; }
      if (!crashed) { this.crashT = -1; this.loose = null; } else this.crashT = st.crash?.time ?? this.crashT + dt;

      /* the pose */
      if (anew) { if (every) { this.from ??= makeWorld(this.rig); this.from.p.set(this.d.p); this.from.q.set(this.d.q); }
      const stance = real(shoes ? 'sk_glide' : hover ? 'hv_cruise' : 'cruise'), rest = this.kit.clip(stance) ?? this.kit.clip([...names][0])!; sample(this.rig, rest, this.clock, true, this.pose); this.step(rest.name, 1, this.clock, rest); const straight = quat.axis(Y, -clamp(skew, -0.75, 0.75 + askew));
      if (crashed) { this.mixIn('bail', smooth(0, 0.12, this.crashT), this.crashT); }
      else {
        const toeSide = smooth(0.6, -0.6, e.side), low = e.tuck * (1 - e.arms) * (1 - 0.5 * e.gun), bend = 1 - 0.45 * e.tuck;
        if (shoes) {
          this.mixIn('sk_tuck', low * (1 - stop)); this.mixIn('sk_carve_l', e.heel * bend); this.mixIn('sk_carve_r', e.toe * bend); this.mixIn('sk_brake', Math.max(e.arms * (1 - stop), e.air * 0.3)); this.mixIn(st.board > 0 ? 'sk_stop_l' : 'sk_stop_r', stop);
          this.mixIn('sk_stride', e.push, (names.has('sk_stride') ? (this.leg + this.stride) / 2 : this.stride) * (this.kit.clip(real('sk_stride'))?.duration ?? 1)); if (!beside) this.mixIn('sk_idle', e.still); this.cover('cheer', e.cheer * (1 - e.still), this.clock, straight);
        } else if (hover) {
          this.mixIn('hv_tuck', Math.max(low * (1 - 0.75 * e.slide), e.push * 0.5)); this.mixIn('carve_heel', e.heel * 0.7 * bend); this.mixIn('carve_toe', e.toe * 0.7 * bend); this.mixIn('airbrake', Math.max(e.arms * free, e.air * 0.3)); this.mixIn('hv_drift', e.slide * (1 - toeSide)); this.mixIn('slide_toe', e.slide * toeSide * 0.55); this.mixIn('cheer', e.cheer * (1 - e.still));
        } else {
          this.mixIn('tuck', low * (1 - 0.75 * e.slide)); this.mixIn('carve_heel', e.heel * bend); this.mixIn('carve_toe', e.toe * bend); this.mixIn('airbrake', e.arms * free);
          this.mixIn('slide_heel', e.slide * smooth(-0.6, 0.6, e.side)); this.mixIn('slide_toe', e.slide * toeSide); this.mixIn('airbrake', e.air * 0.3); this.mixIn('push', e.push, this.stride * (this.kit.clip('push')?.duration ?? 0.9)); this.mixIn('cheer', e.cheer * (1 - e.still));
        }
        this.mixIn(this.styled ? this.style : 'idle', beside); this.mixIn('leap', e.leap); this.mixIn('struck', e.struck * (1 - e.leap)); if (stomp) this.mixIn('stomp', slam, stomp.t);
        // hands that would lie on the back in a tuck stay in front when something is strapped there
        e.strap = late(e.strap, armed && !hover && names.has('hv_tuck') ? 1 : 0, 8); const c = e.strap > 0.002 ? this.kit.clip('hv_tuck') : null; if (c) { sample(this.rig, c, this.clock, true, this.tmp); blend(this.pose, this.tmp, e.strap * low * (1 - stop) * (1 - 0.75 * e.slide) * (1 - beside) * (1 - Math.max(e.leap, e.struck)), this.kit.arms); }
        /* and over it whatever the arms are busy with */
        const calm = 1 - e.struck; this.busy = Math.max(e.struck, e.leap); this.cover('aim', e.gun * calm, this.clock, straight); if (shot && armed) this.cover('fire', e.gun * calm * smooth(0, 0.03, shot.t) * smooth(0, 0.1, lasts('fire') - shot.t), shot.t, straight); for (const o of this.acts) if (o !== shot) { const w = during(o); this.busy = Math.max(this.busy, w); if (o !== stomp) this.cover(o.name, w * calm, o.t, straight); }
      }
      this.calm((crashed ? 26 : this.acts.length || e.struck > 0.1 ? 24 : 13) * step, snap); forward(this.rig, this.pose, this.w); }
      const B = this.bone, toeSlide = shoes ? 0 : e.slide * smooth(0.6, -0.6, e.side), heelSlide = shoes ? 0 : e.slide - toeSlide;

      /* the deck tips into the turn, the trucks steer, the body leans a little beyond its pose; shoes roll over the edge of their wheels, a hoverboard banks */
      const bank = clamp(e.lean, -1, 1), wob = (st.wobble ?? 0) * Math.sin(time * 38) * 0.05, tip = hover ? bank * 0.30 * (1 - 0.35 * e.slide) * (1 - e.still) : bank * 0.17 * (1 - 0.55 * e.slide), steer = bank * 0.15 * (1 - e.slide), PIVOT = hover ? 0.24 : DECK * 0.55, bob = hover ? 0.014 * Math.sin(time * 2.3 + this.rig.n) + 0.006 * Math.sin(time * 5.1) : 0, roll = shoes ? bank * 0.17 * (1 - stop) * (1 - e.still) : 0;
      const tilt = m4.mul(m4.make(), base, m4.trs(m4.make(), [0, PIVOT + bob, 0], quat.mul(quat.axis(Z, tip + wob), quat.axis(X, hover ? (0.07 * e.tuck - 0.13 * e.arms) * (1 - e.still) + 0.012 * Math.sin(time * 1.7) : 0)), 1)), body = m4.make(), side = beside * (shoes ? ASIDE : 0);
      if (crashed) m4.trs(body, v3.mad(at, up, e.high), quat.axis(Y, st.yaw), 1);
      else if (shoes) m4.mul(body, base, m4.mul(m4.make(), m4.trs(m4.make(), [side, 0, 0], quat.axis(Z, roll), 1), m4.trs(m4.make(), [0, e.high, 0], ONE, 1)));
      else m4.mul(body, tilt, m4.trs(m4.make(), [0, e.high - PIVOT - bob * beside, 0], quat.axis(Z, e.lean * 0.10 * (1 - e.slide * 0.7)), 1));
      // the wheels under a shoe stay where they touch the road while the body rolls over them, and never go into it when the foot bends
      const sole = own.restP[(own.at.get('foot_l') ?? 0) * 3 + 1] + SHOES, back = quat.axis(Z, -roll), h = sole + this.drop, foot = (k: number): V3 => { const f: V3 = [this.feet[k], this.feet[k + 1] + this.drop, this.feet[k + 2]]; if (shoes) { const g = this.bone[k ? 'foot_r' : 'foot_l'] * 4, d = quat.mul(turned(k), quat.inv(this.rig.restQ.subarray(g, g + 4))); f[1] = Math.max(f[1], -e.high - Math.min(quat.rot(d, [0, -h, 0.15])[1], quat.rot(d, [0, -h, -0.09])[1])); } if (!roll) return f; const q = quat.rot(back, [f[0], f[1] - h + e.high, f[2]]); return [q[0], q[1] - e.high + h, q[2]]; }, turned = (k: number) => quat.norm([this.feet[k + 3], this.feet[k + 4], this.feet[k + 5], this.feet[k + 6]]);

      if (anew) {
      if (!crashed) {
        // legs take up the road: the hips sink and rise while the feet stay where they are
        const shake = Math.sin(time * 61 + this.rig.n) * 0.0016 * sat(speed / 20) * (hover ? 0.2 : 1), dip = clamp(-0.075 * e.bump - 0.05 * e.air + 0.03 * Math.sin(this.clock * 1.9) * 0.3, -0.13, 0.06 * (1 - e.hand)) + shake; const a = this.rig.parent[B.pelvis], sink = quat.rot(quat.inv(a < 0 ? this.rig.baseQ : rotOf(this.w, a)), [0, dip, 0]); for (let i = 0; i < 3; i++) this.pose.t[B.pelvis * 3 + i] += sink[i];
        const chest = this.facing(B.spine_02); turn(this.rig, this.pose, this.w, B.spine_02, quat.axis(v3.norm(v3.cross(Y, chest)), e.bump * 0.05)); forward(this.rig, this.pose, this.w);
        reach(this.rig, this.pose, this.w, B.thigh_l, B.calf_l, B.foot_l, foot(0), turned(0)); reach(this.rig, this.pose, this.w, B.thigh_r, B.calf_r, B.foot_r, foot(7), turned(7)); for (const l of this.kit.leg) forward(this.rig, this.pose, this.w, l);
        if (close) this.limbs.legs(this.pose, this.w, step, snap || !this.near, 0.05);
        // eyes stay on the road ahead whatever the board does
        e.look = late(e.look, -e.lean * 0.34 * (1 - 0.8 * e.gun), 5); const face = this.facing(B.head);
        const turnBy = wrapPi(-skew + e.look), aim = v3.norm([Math.sin(turnBy), -0.10 + 0.05 * e.tuck, Math.cos(turnBy)]); let d = quat.between(v3.norm(face), aim); const ang = 2 * Math.acos(clamp(Math.abs(d[3]), 0, 1)), most = 1.05 - 0.55 * toeSlide - 0.2 * heelSlide, lim = ang > most ? most / ang : 1, w = lim * (0.92 - 0.47 * toeSlide - 0.2 * heelSlide) * (1 - e.cheer * 0.6) * (1 - e.still * (beside && names.has('style_0') ? 0.85 : 0.5));
        if (d[3] < 0) d = [-d[0], -d[1], -d[2], -d[3]]; const part = (k: number) => quat.norm([d[0] * k, d[1] * k, d[2] * k, 1 + (d[3] - 1) * k]); turn(this.rig, this.pose, this.w, B.neck_01, part(w * 0.4)); forward(this.rig, this.pose, this.w, this.kit.neck); turn(this.rig, this.pose, this.w, B.head, part(w * 0.6)); forward(this.rig, this.pose, this.w, this.kit.head);
      } else if (close) this.limbs.legs(this.pose, this.w, step, snap || !this.near, 0.05 - DECK);

      // a glove on the road, at the height of the road under it
      if (!crashed) {
        const l = posOf(this.w, B.hand_l), r = posOf(this.w, B.hand_r); if (this.low ? l[1] < r[1] - 0.12 : r[1] < l[1] - 0.12) this.low = 1 - this.low;
        // each hand goes down and comes up by itself, so that a change of hands is no jump
        for (let i = 0; i < 2; i++) { const k = this.down[i] = late(this.down[i], flags & F.HandDown && this.low === i ? 1 - e.gun : 0, 13); if (k < 0.02) continue; const h = i ? 'r' : 'l', P = m4.point(body, i ? r : l), y = ground(P[0], P[2], st.s) + 0.055, T: V3 = [P[0], mix(P[1], y, k), P[2]]; reach(this.rig, this.pose, this.w, B[`upperarm_${h}`], B[`lowerarm_${h}`], B[`hand_${h}`], m4.point(m4.invert(m4.make(), body), T), rotOf(this.w, B[`hand_${h}`])); forward(this.rig, this.pose, this.w); }
      }
      if (close) {
        // hands stay above the deck and, beside it, above the road, which is not level in the frame of a leaning body
        const along = (i: number) => body[i] * up[0] + body[i + 1] * up[1] + body[i + 2] * up[2], ux = along(0), uy = Math.max(0.3, along(4)), uz = along(8), u0 = along(12) - v3.dot(at, up), wide = hover ? 0.17 : 0.12, plank = !crashed && !shoes && beside < 0.5;
        let steel: Wall | null = null; if (car) {
          look(car); const side = into(at[0], at[1], at[2]).x < 0 ? -1 : 1, a = car.yaw, way: V3 = [Math.cos(a) * side, 0, -Math.sin(a) * side]; steel = { out: [0, 4, 8].map(k => body[k] * way[0] + body[k + 1] * way[1] + body[k + 2] * way[2]) as V3, deep: (x, y, z) => { const p = m4.point(body, [x, y, z]); return wall(side, p[0], p[1], p[2]); } };
        }
        this.limbs.arms(this.pose, this.w, step, snap || !this.near, (x, z) => { const road = -(u0 + ux * x + uz * z) / uy; return plank ? mix(Math.max(road, 0), road, smooth(wide, wide + 0.1, Math.abs(x))) : road; }, crashed ? [0, 0] : [sat(this.down[0] * 1.2), sat(this.down[1] * 1.2)], steel);
      }
      this.near = close; this.grasp();
      }
      this.settle(dt, every, anew); this.glove = null; if (!crashed && this.down[this.low] > 0.02) { const g = m4.point(body, posOf(this.d, this.low ? B.hand_r : B.hand_l)); this.glove = [g[0], g[1] - 0.05, g[2]]; }
      this.carry(v, body, dt, time, away, armed); this.wear(body); this.root = body; this.yaw = st.yaw;
      if (shoes) this.skates(body, away); else this.board(v, base, tilt, mid, steer, dt, speed, ground, away);
      if (this.fresh) { this.was.set(this.rows); this.fresh = false; }
    }

    /** The drawn bones for this picture. */
    settle(dt: number, every: number, anew: boolean) {
      if (!every || this.fresh) { this.d = this.w; this.gone = 1; return; } const { p, q } = this.w, A = this.from ?? this.w, o = this.d = this.soft ??= makeWorld(this.rig), f = this.gone = Math.min(1, (anew ? 0 : this.gone) + dt / every), g = 1 - f;
      for (let i = 0; i < p.length; i++) o.p[i] = A.p[i] * g + p[i] * f;
      for (let i = 0; i < q.length; i += 4) { const a = A.q[i], b = A.q[i + 1], c = A.q[i + 2], d = A.q[i + 3], x = q[i], y = q[i + 1], z = q[i + 2], w = q[i + 3], h = a * x + b * y + c * z + d * w < 0 ? -f : f, X = a * g + x * h, Y = b * g + y * h, Z = c * g + z * h, W = d * g + w * h, l = 1 / Math.sqrt(X * X + Y * Y + Z * Z + W * W); o.q[i] = X * l; o.q[i + 1] = Y * l; o.q[i + 2] = Z * l; o.q[i + 3] = W * l; }
    }

    /** The hand turns so that the barrel looks down the road, the launcher sits in it, and the other hand finds the front grip unless it has something else to do; the hands let go slowly even when the launcher is gone at once. */
    grasp() {
      const k = this.e.gun, hold = k > 0.01 ? this.kit.hold() : null; if (!hold) return; const B = this.bone, p = this.rig.parent[B.hand_r], hand = quat.nlerp(rotOf(this.w, B.hand_r), this.grip, k); this.pose.r.set(quat.norm(quat.mul(quat.inv(rotOf(this.w, p)), hand)), B.hand_r * 4); forward(this.rig, this.pose, this.w, this.kit.arm[1]);
      const q = quat.norm(quat.mul(hand, hold.gun)), at = v3.add(posOf(this.w, B.hand_r), quat.rot(q, GRIP)), f = smooth(0.2, 1, k) * (1 - this.busy), l = v3.mix(posOf(this.w, B.hand_l), v3.add(at, quat.rot(q, hold.left)), f);
      reach(this.rig, this.pose, this.w, B.upperarm_l, B.lowerarm_l, B.hand_l, l, quat.nlerp(rotOf(this.w, B.hand_l), quat.mul(q, hold.turn), f)); forward(this.rig, this.pose, this.w, this.kit.arm[0]);
    }

    /** Launcher, head lamp and drone. */
    carry(v: RiderView, body: Mat4, dt: number, time: number, away: number, armed: boolean) {
      const st = v.state, B = this.bone, k = this.e.gun; this.muzzle = null; this.lamp = null; this.packed = armed; this.lit = (st.flags & F.Lamp) !== 0;
      const hold = k > 0.01 ? this.kit.hold() : null; let q: Quat = ONE, at: V3 = [0, 0, 0]; if (hold) { q = quat.norm(quat.mul(rotOf(this.d, B.hand_r), hold.gun)); at = v3.add(posOf(this.d, B.hand_r), quat.rot(q, GRIP)); }
      if (armed && has('gear', 'launcher')) {
        const m = this.on(m4.make(), B.spine_03, this.kit.pack()); if (hold) m4.trs(m, v3.mix([m[12], m[13], m[14]], at, k), quat.nlerp(quat.fromMat(m), q, k), st.flags & F.Armed ? 1 : Math.max(0.01, smooth(0.02, 0.4, k)));
        if (this.falls && this.slung) { const { p, q: turned } = this.slung, chest = this.on(m4.make(), B.spine_03, m4.trs(m4.make(), p, turned, 1)), f = smooth(0, 0.2, this.crashT); m4.trs(m, v3.mix([chest[12], chest[13], chest[14]], [m[12], m[13], m[14]], f), quat.nlerp(quat.fromMat(chest), quat.fromMat(m), f), 1); }      // from the hands to the back
        const g = m4.mul(m4.make(), body, m); this.muzzle = m4.point(g, spot('gear', 'muzzle', [0, 0.085, 0.45])); if (away < 160) this.put('launcher', 'launcher', g, away < 12 ? 0 : 1);
      }
      if (st.flags & F.Lamp) { const m = this.on(body, B.head, this.kit.lamp()), d: V3 = v3.norm([m[8], m[9], m[10]]); this.lamp = { p: m4.point(m, [0, 0.002, 0.045]), d }; if (has('gear', 'headlamp') && away < 40) this.put('headlamp', 'headlamp', m, away < 9 ? 0 : 1, WHITE, undefined, false); }
      if (st.flags & F.Drone && has('gear', 'drone')) {
        const fx = Math.sin(st.yaw), fz = Math.cos(st.yaw), want: V3 = [st.x + fx * FLY[2] + fz * FLY[0], st.y + FLY[1] + 0.06 * Math.sin(time * 3.1), st.z + fz * FLY[2] - fx * FLY[0]], o = this.fly ??= { p: v3.add(want, [0, this.fresh ? 0 : 4, 0]), at: [st.x, st.y, st.z], yaw: st.yaw, kick: 0 }; if (this.fresh) { o.p = want; o.at = [st.x, st.y, st.z]; o.yaw = st.yaw; }
        // it rides along with the rider and catches up with every change a little late
        const far = ((st.x - o.at[0]) * fx + (st.z - o.at[2]) * fz) * 0.98, go = v3.add(o.p, [fx * far, st.y - o.at[1], fz * far]), f = 1 - Math.exp(-(7 + 16 * o.kick) * dt); o.at = [st.x, st.y, st.z]; o.kick *= Math.exp(-6 * dt); o.p = v3.mix(go, v3.add(want, [-fx * 0.45 * o.kick, 0.12 * o.kick, -fz * 0.45 * o.kick]), f); if (v3.len(v3.sub(o.p, want)) > 9) o.p = want; o.yaw += wrapPi(st.yaw - o.yaw) * f;
        const q = quat.mul(quat.mul(quat.axis(Y, o.yaw), quat.axis(X, 0.16 * sat(v3.len([st.vx, 0, st.vz]) / 12) + 0.02 * Math.sin(time * 5) - 0.5 * o.kick)), quat.axis(Z, 0.25 * st.lean)), m = m4.trs(m4.make(), o.p, q, 1);
        if (away < 300) this.put('drone', 'drone', m, away < 14 ? 0 : 1); if (away < 70 && lib.models.has('drone_rotor')) for (let i = 0; i < 4; i++) this.put(`rotor${i}`, 'drone_rotor', m4.mul(m4.make(), m, m4.trs(m4.make(), spot('gear', `rotor_${i}`, [i & 1 ? -0.162 : 0.162, 0.036, i & 2 ? -0.162 : 0.162]), quat.axis(Y, time * (i === 1 || i === 2 ? 71 : -67)), 1)), away < 9 ? 0 : 1, WHITE, undefined, false);
      } else this.fly = null;
    }

    /** Wheel frames below both shoes. */
    skates(body: Mat4, away: number) {
      this.rear = []; this.jets = this.hover = this.deck = null; const there = has('gear', 'skate_l') && lib.models.has('skate_r');
      ['l', 'r'].forEach((k, i) => { const m = this.on(body, this.bone[`foot_${k}`], this.kit.sole[i]); if (there && away < 120) this.put(`skate_${k}`, `skate_${k}`, m, away < 9 ? 0 : 1); this.rear.push(m4.point(m, [0, -SHOES, -0.04])); });
    }

    /** A board without its rider: it bounces and turns over, comes to lie flat on its wheels or its back, and rolls or scrapes on until it stands. */
    slip(o: NonNullable<Actor['loose']>, up: V3, mid: number, dt: number, road: number) {
      const hover = this.gear === Gear.Hover, m = lib.models.get(hover ? (this.who === 7 ? 'hover_b' : 'hover_a') : this.gear === Gear.Jet ? 'jetboard' : 'deck'), lo = m?.min ?? [-0.12, 0.08, -0.5], hi = m?.max ?? [0.12, 0.13, 0.5], y0 = hover ? lo[1] : 0;
      o.v[1] -= 9.81 * dt; o.p = v3.mad(o.p, o.v, dt); const l = v3.len(o.w); if (l > 0.02) o.q = quat.norm(quat.mul(quat.axis(v3.mul(o.w, 1 / l), l * dt * smooth(0.06, 0.34, this.crashT)), o.q));
      // how far its lowest corner is from the point it turns about
      const deep = () => { const c = quat.rot(o.q, [(hi[0] + lo[0]) / 2, (hi[1] + y0) / 2 - mid, (hi[2] + lo[2]) / 2]), part = (a: V3, h: number) => Math.abs(v3.dot(quat.rot(o.q, a), up)) * h; return part([1, 0, 0], (hi[0] - lo[0]) / 2) + part(Y, (hi[1] - y0) / 2) + part(Z, (hi[2] - lo[2]) / 2) - v3.dot(c, up); };
      const lift = () => { const h = (o.p[1] - road) * up[1] - deep(); if (h < 0) o.p[1] -= h / up[1]; return h; }; if (lift() >= 0) return;
      const into = v3.dot(o.v, up), hard = into < -0.8; if (into < 0) o.v = v3.mad(o.v, up, -into * (hard ? 1.32 : 1)); o.w = v3.mul(o.w, hard ? 0.7 : Math.exp(-7 * dt));
      const top = quat.rot(o.q, Y), on = v3.dot(top, up), k = 1 - Math.exp(-9 * dt), t = quat.between(top, on < 0 ? v3.mul(up, -1) : up); o.q = quat.norm(quat.mul(quat.nlerp(ONE, t, k), o.q)); lift();
      const along = quat.rot(o.q, Z), f = !hover && on > 0.9 ? v3.dot(o.v, along) : 0, rest = v3.mad(o.v, along, -f), s = v3.len(rest); o.v = v3.add(v3.mul(rest, s > 0 ? Math.max(0, 1 - 6 * dt / s) : 0), v3.mul(along, f * Math.exp(-0.5 * dt)));
    }

    /** What is under the feet, or tumbles down the road after a fall: `alone` = where the body says it is. */
    board(v: RiderView, base: Mat4, tilt: Mat4, mid: number, steer: number, dt: number, speed: number, ground: (x: number, z: number, s: number) => number, away: number, alone?: Mat4) {
      const st = v.state, L = v.look, hover = this.gear === Gear.Hover, o = alone ? null : this.loose, free = !!(o || alone); let ride = alone ?? base; if (o) {
        this.slip(o, v3.norm(v.up), mid, dt, ground(o.p[0], o.p[2], st.s)); ride = m4.trs(m4.make(), o.p, o.q, 1); m4.mul(ride, ride.slice(), m4.trs(m4.make(), [0, -mid, 0], ONE, 1));
      }
      this.jets = this.hover = null; this.rear = []; const lowered = (h: number) => this.deck = free ? ride : m4.mul(m4.make(), tilt, m4.trs(m4.make(), [0, -h, 0], ONE, 1));
      if (hover) {
        const deck = lowered(0.24), kind = this.who === 7 ? 'hover_b' : 'hover_a'; if (has('hover', kind)) this.put('deck', kind, deck, away < 12 ? 0 : 1); else this.put('deck', 'deck', m4.mul(m4.make(), deck, m4.trs(m4.make(), [0, HOVER - DECK, 0], ONE, 1)), away > 14 ? 1 : 0, WHITE, [0, 0, L.board * 0.25, 0]);
        this.hover = [spot('hover', 'glow_f', [0, 0.222, 0.245]), spot('hover', 'glow_r', [0, 0.222, -0.245])].map(p => m4.point(deck, p)); return;
      }
      const deck = lowered(DECK * 0.55), wheel = lin(L.wheels), light = lib.models.has('deck_near'), far = away > (light ? 9 : 14) ? 1 : 0, small = away <= (light ? 9 : this.gear === Gear.Jet ? 12 : 14);              // the far deck has trucks and wheels in one piece with it
      this.spin = (this.spin + speed * Math.cos(st.board) / WHEEL * dt) % (Math.PI * 2);
      if (this.gear === Gear.Jet) { if (has('gear', 'jetboard')) this.put('deck', light && small ? 'jetboard_near' : 'jetboard', deck, small ? 0 : 1); const d = v3.norm([-deck[8], -deck[9], -deck[10]]); this.jets = [spot('gear', 'jet_l', [0.075, 0.14, -0.55]), spot('gear', 'jet_r', [-0.075, 0.14, -0.55])].map(p => ({ p: m4.point(deck, p), d })); }
      if (this.gear !== Gear.Jet || !lib.models.has('jetboard')) this.put('deck', light && small ? 'deck_near' : 'deck', deck, far, WHITE, [0, 0, L.board * 0.25, 0]);
      for (const [t, truck, sg, ws] of TRUCKS) {
        if (!small && sg < 0) continue; const tp = piv(t), tq = quat.axis(Y, free ? 0 : sg * steer), tm = m4.mul(m4.make(), ride, m4.trs(m4.make(), tp, tq, 1)); if (small) this.put(t, truck, tm, far);
        for (const [n, model] of ws) { const p = v3.sub(piv(n), tp); if (small) this.put(n, model, m4.mul(m4.make(), tm, m4.trs(m4.make(), p, quat.axis(X, this.spin), 1)), far, wheel); if (sg > 0) { const q = m4.point(tm, p); this.rear.push([q[0], q[1] - WHEEL, q[2]]); } }
      }
    }

    /** The dye of a material by its name, worked out once for everything he wears. */
    worn: Appearance | null = null; dyes = new Map<string, number[]>(); dye = (name: string): number[] => { let c = this.dyes.get(name); if (!c) { const n = name.toLowerCase(), k = DYED.find(k => n.includes(k)); this.dyes.set(name, c = k ? lin(this.worn![k]) : WHITE); } return c; };
    submit(v: RiderView, lod: number, hidden = false) {
      const L = v.look, speed = v.state.speed ?? Math.hypot(v.state.vx, v.state.vz); if (L !== this.worn) { this.worn = L; this.dyes.clear(); }
      scene.addSkinned({ model: this.kit.model, joints: this.rows, prev: this.was, tints: this.dye, flutter: 0.12 + sat(speed / 24) * 1.1, lod, hold: v.hero, center: [v.state.x, v.state.y + 1, v.state.z], hidden });
      for (const p of this.drawn) scene.add({ model: p.model, m: p.m, prev: p.prev, tint: p.tint, extra: p.extra, lod: p.lod, shadow: p.shadow, hidden });
    }
  }

  /** Clips that a ride comes to sooner or later. They are read and measured once all characters are, or the first slide and the first fall would cost a picture. */
  const later = ['push', 'slide_heel', 'slide_toe', 'bail', 'idle', 'sk_stride', 'sk_brake', 'sk_stop_l', 'sk_stop_r', 'sk_idle', 'hv_drift', 'leap', 'struck', 'stomp', 'cheer'];
  const actors = new Map<string, Actor>(), get = <T,>(id: string, f: (o: Actor) => T | null): T | null => { const o = actors.get(id); return o ? f(o) : null; };
  return {
    prepare(ms = 4, all = true) {
      for (const until = performance.now() + ms; ;) {
        if (!making.size) { const c = all && CHARACTERS.find(q => !kits.has(q.model) && lib.gltf.get(q.model)?.skins.length); if (c) known(c.model, false); }
        if (!making.size) { const n = later.shift(); if (n === undefined) return false; const m = real(n); stepsOf(m); for (const k of kits.values()) k?.clip(m); if (performance.now() >= until) return true; continue; }
        const [model, it] = making.entries().next().value!, r = it.next(); if (r.done) { making.delete(model); kits.set(model, r.value); }
        if (performance.now() >= until) return true;
      }
    },
    draw(views, dt, time, eye, ground, cars = [], seen) {
      tick++; traffic = cars; for (const v of views) {
        const who = characterOf(v.look.who).id, gear = gearFor(who, v.look.gear), kit = kitOf(who); let o = actors.get(v.id);
        // another body or another gear: a new actor, who goes on where the old one was
        if (!o || o.kit !== kit || o.gear !== gear || o.who !== who) { const n = new Actor(kit, gear, who); if (o) { n.clock = o.clock; n.fly = o.fly; n.stride = o.stride; n.leg = o.leg; n.acts = o.acts; n.seen = o.seen; } actors.set(v.id, o = n); }
        // nobody rides that far within a frame: put back on the road, or blinked ahead
        const st = v.state, here: V3 = [st.x, st.y, st.z], pace = v3.len([st.vx, st.vy, st.vz]); if (o.seen < tick - 1 || (o.at && v3.len(v3.sub(here, o.at)) > 3 + 1.5 * dt * Math.max(pace, o.pace))) o.fresh = true; o.at = here; o.pace = pace; o.seen = tick; const [d, lod] = level(v, eye);
        const every = v.hero || !seen ? 0 : often(d, seen(st.x, st.y + 1, st.z, 1.5)), hidden = !v.hero && !v.body && !!s.sight?.hides(st.x, st.y, st.z, st.s);
        o.update(v, dt, time, ground, v.hero ? Math.min(d, 6) : d, lod < 2 && every < UNSEEN, every); o.submit(v, lod, hidden);
      }
      for (const [id, o] of actors) if (o.seen < tick - 600) { actors.delete(id); aiming.delete(id); }
    },
    head: id => get(id, o => o.head), glove: id => get(id, o => o.glove), wheels: id => get(id, o => (o.rear.length ? o.rear : null)),
    jets: id => get(id, o => o.jets), muzzle: id => get(id, o => o.muzzle), drone: id => get(id, o => o.fly && [...o.fly.p] as V3), lamp: id => get(id, o => o.lamp), hover: id => get(id, o => o.hover),
    figure: id => get(id, o => o.tie()),
    aim(id, on) { if (on) aiming.add(id); else aiming.delete(id); },
    play(id, clip) { const o = actors.get(id); if (!o) return; if (clip === 'zap') { if (o.fly) o.fly.kick = 1; return; } if (!ONCE.has(clip) || clip === 'bail' || !o.kit.clip(real(clip))) return; o.acts = [...o.acts.filter(a => a.name !== clip), { name: clip, t: 0 }].slice(-3); },
    jump(id) { const o = actors.get(id); if (o) o.fresh = true; }, settle() { tick += 2; }, rest() { for (const o of actors.values()) o.acts = []; },
  };
}
function quatOf(m: Mat4): Quat {
  const t = m[0] + m[5] + m[10]; if (t > 0) { const s = Math.sqrt(t + 1) * 2; return [(m[6] - m[9]) / s, (m[8] - m[2]) / s, (m[1] - m[4]) / s, s / 4]; }
  if (m[0] > m[5] && m[0] > m[10]) { const s = Math.sqrt(1 + m[0] - m[5] - m[10]) * 2; return [s / 4, (m[4] + m[1]) / s, (m[8] + m[2]) / s, (m[6] - m[9]) / s]; }
  if (m[5] > m[10]) { const s = Math.sqrt(1 + m[5] - m[0] - m[10]) * 2; return [(m[4] + m[1]) / s, s / 4, (m[9] + m[6]) / s, (m[8] - m[2]) / s]; }
  const s = Math.sqrt(1 + m[10] - m[0] - m[5]) * 2; return [(m[8] + m[2]) / s, (m[9] + m[6]) / s, s / 4, (m[1] - m[4]) / s];
}
