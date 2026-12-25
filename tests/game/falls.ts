/** Falls for tests: the real characters in the poses they ride in, the real cars, an even road or the real one, and measurements that share nothing with the solver. */
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { decodePng, parseGltf, toFloat, type Files } from '../../src/engine/files.ts';
import { loadLand } from '../../src/engine/land.ts';
import { m4, quat, rng, v3, type Mat4, type Quat, type V3 } from '../../src/engine/math.ts';
import { createLink, planOf, type Link } from '../../src/engine/parts.ts';
import { blend, forward, makePose, makeRig, makeWorld, readClips, rotOf, sample, type Clip, type Rig, type World } from '../../src/engine/skeleton.ts';
import { DECKS, PARENT, newPose, type Deck, type Plan, type Pose, type Start } from '../../src/game/body.ts';
import { createFall, type CarHit, type Fall } from '../../src/game/fall.ts';
import { collectObstacles, createHazards, gap, type Hazards, type InstanceData, type Solid } from '../../src/game/obstacles.ts';
import { roadPlace, type Fence, type Place } from '../../src/game/place.ts';
import { distanceTo, frameOf, readNature, readShapes, type CarKind, type Shapes } from '../../src/game/shapes.ts';
import { smooth } from '../../src/game/math.ts';
import { createTrack, fenceAt, heightAt, type Road } from '../../src/game/track.ts';
import { TrackFlag, type CarView, type Ground, type TrackData } from '../../src/game/types.ts';
import { createTraffic } from '../../src/game/traffic.ts';

export const NAMES = ['rider_a', 'rider_b', 'rider_c', 'rider_d', 'rider_e', 'rider_f', 'alien_a', 'alien_b'], KINDS: CarKind[] = ['wagon', 'van', 'pickup'],
  CLIPS = ['tuck', 'tuck', 'cruise', 'carve_heel', 'carve_toe', 'slide_heel', 'slide_toe', 'airbrake'];
const assets = join(import.meta.dirname, '../../public/assets'), there = (...l: string[]) => l.every(p => existsSync(join(assets, p))), bytes = (p: string) => {
  const b = readFileSync(join(assets, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) as ArrayBuffer;
};
const files = { bytes: async (p: string) => bytes(p), json: async (p: string) => JSON.parse(readFileSync(join(assets, p), 'utf8')) } as unknown as Files;
export const ready = there('world/cars.png', 'models/rider_anim.glb', ...NAMES.map(n => `models/${n}.glb`)), roadReady = ready && there('world/track.json', 'world/world.json', 'world/height.png', 'world/far_height.png', 'world/instances.json');

/* ---------- people and cars ---------- */
/** The mesh of somebody in the finest level: rest positions, bones and weights. */
export interface Skin { at: Float32Array; bone: ArrayLike<number>; share: Float32Array }
export interface Person { name: string; rig: Rig; plan: Plan; link: Link; clips: Map<string, Clip>; skin: Skin[] }
export async function people(names: readonly string[] = NAMES, skates = 0): Promise<Person[]> {
  const anim = await parseGltf(files, 'models/rider_anim.glb'), own = makeRig(anim), out: Person[] = [];
  for (const name of names) {
    const g = await parseGltf(files, `models/${name}.glb`), rig = makeRig(g), plan = planOf(g, rig, skates), node = g.nodes.find(n => n.skin >= 0 && n.name.endsWith('LOD0'))!;
    out.push({ name, rig, plan, link: createLink(rig, plan), clips: readClips(anim, rig, own),
      skin: g.meshes[node.mesh].prims.map(p => ({ at: p.attrs.POSITION.data as Float32Array, bone: p.attrs.JOINTS_0.data, share: toFloat(p.attrs.WEIGHTS_0) })) });
  } return out;
}
export const carShapes = async (): Promise<Shapes> => ({ ...readShapes(await decodePng(bytes('world/cars.png')))!, nature: there('world/nature.png') ? readNature(await decodePng(bytes('world/nature.png')))! : undefined });

export const SOLE = 0.113;                                     // the top of the deck
/** Somebody in the clip `clip` on his board at (x, y, z), heading yaw, leaning, on a road that falls by `pitch`: his bones, the matrix of his model and that of the board. */
export function riding(p: Person, clip: string, time: number, x: number, y: number, z: number, yaw: number, lean = 0, pitch = 0, bank = 0): { world: World; root: Mat4; board: Mat4 } {
  const o = makePose(p.rig), t = makePose(p.rig), world = makeWorld(p.rig); sample(p.rig, p.clips.get('cruise')!, 0.3, true, o); sample(p.rig, p.clips.get(clip)!, time, true, t); blend(o, t, 1); forward(p.rig, o, world);
  const board = m4.trs(m4.make(), [x, y, z], quat.mul(quat.mul(quat.axis([0, 1, 0], yaw), quat.axis([1, 0, 0], pitch)), quat.axis([0, 0, 1], bank)), 1),
    root = m4.mul(m4.make(), board, m4.trs(m4.make(), [0, SOLE, 0], quat.axis([0, 0, 1], lean * 0.27), 1));
  return { world, root, board };
}
/** Where the skin is when the bones are drawn like this; x y z of every vertex. */
export function skinned(p: Person, w: World, origin: ArrayLike<number>): Float32Array[] {
  const { rig } = p, turn: Quat[] = [], from: V3[] = [], to: V3[] = [];
  for (let j = 0; j < rig.n; j++) {
    turn.push(quat.mul(rotOf(w, j), quat.inv([rig.restQ[j * 4], rig.restQ[j * 4 + 1], rig.restQ[j * 4 + 2], rig.restQ[j * 4 + 3]]))); from.push([rig.restP[j * 3], rig.restP[j * 3 + 1], rig.restP[j * 3 + 2]]);
    to.push([w.p[j * 3] + origin[0], w.p[j * 3 + 1] + origin[1], w.p[j * 3 + 2] + origin[2]]);
  }
  const M = turn.map((q, j) => { const a = quat.rot(q, [1, 0, 0]), b = quat.rot(q, [0, 1, 0]), c = quat.rot(q, [0, 0, 1]), t = v3.sub(to[j], quat.rot(q, from[j])); return [...a, ...b, ...c, ...t]; });
  return p.skin.map(s => {
    const n = s.at.length / 3, o = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) for (let k = 0; k < 4; k++) {
      const f = s.share[i * 4 + k]; if (!f) continue; const m = M[s.bone[i * 4 + k]], x = s.at[i * 3], y = s.at[i * 3 + 1], z = s.at[i * 3 + 2]; for (let c = 0; c < 3; c++) o[i * 3 + c] += f * (m[c] * x + m[3 + c] * y + m[6 + c] * z + m[9 + c]);
    }
    return o;
  });
}

/* ---------- places ---------- */
export interface Even { grade?: number; bank?: number; car?: { kind: CarKind; x: number; z: number; v: number } | null; rail?: number | null; things?: Solid[]; left?: number; right?: number }
/** An even road down +Z that falls by `grade` and to -X by `bank`; the car comes up it, `x` metres to the left of the line x = 0. With `rail` a guard rail stands on the left at x = rail. */
export function evenPlace(o: Even = {}): Place {
  const g = o.grade ?? 0.08, b = o.bank ?? 0, c = o.car, l = 1 / Math.sqrt(1 + g * g), fences: Fence[] = [], height = (x: number, z: number) => b * x - g * z, rail = o.rail ?? null;
  const P = {
    s: 1000, d: 0, tx: 0, tz: 1, left: 9, right: 9, surface: 'asphalt' as const, fences, height, near: () => o.things ?? [],
    look(x: number, z: number) {
      P.s = 1000 + z; P.d = -x; fences.length = 0;
      if (rail !== null && Math.abs(x - rail) < 3) fences.push({ x: rail, y: height(rail, z), z, tx: 0, tz: 1, nx: -1, nz: 0, bend: 0, rise: -g, from: -99, to: 99, h: 0.8, wide: 0.3, stuff: 'steel' });
      P.left = (rail ?? o.left ?? 6) - x; P.right = (o.right ?? 10) + x;
    },
    traffic: c ? { count: 1, where: (_: number, ms: number) => 1000 + c.z - c.v * l * ms / 1000, pose(_: number, ms: number, t: CarView) {
      t.id = 1; t.kind = c.kind; t.x = c.x; t.z = c.z - c.v * l * ms / 1000; t.y = height(t.x, t.z); t.yaw = Math.PI; t.pitch = Math.asin(g * l); t.roll = Math.atan(b * l); t.speed = c.v; return true;
    } } : null,
  }; return P;
}
export interface World3 { track: Road; land: Ground; hazards: Hazards; solids: Solid[] }
export async function realRoad(): Promise<World3> {
  const read = <T>(p: string) => JSON.parse(readFileSync(join(assets, 'world', p), 'utf8')) as T, track = createTrack(read<TrackData>('track.json')), land = await loadLand(files, track),
    solids = collectObstacles(['instances.json', 'dress.json', 'crowd.json'].filter(p => there(`world/${p}`)).map(p => read<InstanceData>(p)), track);
  return { track, land, hazards: createHazards(solids), solids };
}

/* ---------- a fall and what is measured ---------- */
export interface Case {
  who: Person; place: Place; at: { world: World; root: Mat4; board: Mat4 }; v: V3; ms?: number; spin?: V3; seed?: number; deck?: Deck | null; seconds?: number;
  /** Height of the ground under a point, for a check that does not use the memory of the body. */
  ground: (x: number, z: number) => number;
  things?: (x: number, z: number) => readonly Solid[]; every?: (fall: Fall, ms: number, step: number) => void;
}
export interface Report {
  hit: CarHit | null; hits: number;
  /** Highest point and length of the flight after the hit (or from the start), its duration, and when he lay still, s. */
  high: number; far: number; air: number; rest: number; spin: number;
  /** Worst gap in a joint; worst strain of a joint, rad; how deep any ball of him was in the car, the ground, a thing; the board the same: all in metres. */
  gap: number; strain: number; backward: number; car: number; ground: number; thing: number; board: number;
  /** For how long an arm, a calf or a foot was more than 2.5 cm within his own trunk, neck or head, once what was drawn at the start is given back: at a stretch, and in all, s. */
  limb: number; limbs: number;
  /** Energy that appeared from nowhere in one step, and in all, J. */
  jump: number; gained: number; nan: boolean; mid: number[][];
}
/** How far the worst arm or lower leg is within trunk, neck or head, by the balls at both ends of each. */
export function pierced(plan: Plan): (B: Float64Array) => number {
  const l = plan.limbs, body = l.filter(q => q[0] < 3), arms = l.filter(q => q[0] === 4 || q[0] === 6), legs = l.filter(q => q[0] === 8 || q[0] === 9 || q[0] === 11 || q[0] === 12), c01 = (x: number) => Math.max(0, Math.min(1, x));
  const deep = (B: Float64Array, [, a, b]: readonly number[], [, c, d]: readonly number[]): number => {
    const P = (i: number): V3 => [B[i * 4], B[i * 4 + 1], B[i * 4 + 2]], p = P(a), q = P(c), u = v3.sub(P(b), p), v = v3.sub(P(d), q), w = v3.sub(p, q), uu = v3.dot(u, u) + 1e-9, vv = v3.dot(v, v) + 1e-9, uv = v3.dot(u, v), uw = v3.dot(u, w), vw = v3.dot(v, w);
    let s = c01((uv * vw - uw * vv) / (uu * vv - uv * uv + 1e-9)); const t = c01((uv * s + vw) / vv); s = c01((uv * t - uw) / uu); const r = (i: number, j: number, f: number) => B[i * 4 + 3] + (B[j * 4 + 3] - B[i * 4 + 3]) * f;
    return r(a, b, s) + r(c, d, t) - v3.len(v3.sub(v3.mad(w, u, s), v3.mul(v, t)));
  };
  return B => { let most = 0; for (const t of body) { for (const e of arms) most = Math.max(most, deep(B, e, t)); if (t[0] < 2) for (const e of legs) most = Math.max(most, deep(B, e, t)); } return most; };
}
/** Both sides of every joint, marked at the start and followed by the poses alone. Back and neck are curves of several bones, their joints lie halfway between what both sides say. */
export function gaps(plan: Plan): (p: Pose) => number {
  const mark: [V3, V3][] = [], P = (p: Pose, i: number): V3 => [p.p[i * 3], p.p[i * 3 + 1], p.p[i * 3 + 2]], Q = (p: Pose, i: number): Quat => [p.q[i * 4], p.q[i * 4 + 1], p.q[i * 4 + 2], p.q[i * 4 + 3]],
    at = (p: Pose, i: number, m: V3) => v3.add(P(p, i), quat.rot(Q(p, i), m)), back = (p: Pose, i: number, w: V3) => quat.rot(quat.inv(Q(p, i)), v3.sub(w, P(p, i)));
  return p => {
    let most = 0; const first = !mark.length;
    for (let j = 1; j < plan.joint.length; j++) {
      const a = PARENT[j];
      if (first) {
        const w = j < 3 ? v3.mix(at(p, a, v3.sub(plan.joint[j] as V3, plan.joint[a] as V3)), P(p, j), 0.5) : P(p, j); mark[j] = [back(p, a, w), back(p, j, w)];
      } else most = Math.max(most, v3.len(v3.sub(at(p, a, mark[j][0]), at(p, j, mark[j][1]))));
    }
    return most;
  };
}
/** How far elbows and knees are bent the wrong way, rad, from the bones alone: the axis is the one about which they are bent in the rest pose. */
export function backward(plan: Plan): (p: Pose) => number {
  const list = [4, 6, 8, 11].map(j => {
    const a = PARENT[j], u = v3.norm(v3.sub(plan.end[a] as V3, plan.joint[a] as V3)), end = j === 4 || j === 6 ? (() => { const on = plan.balls.filter(b => b.part === j); return on[2].at as V3; })() : plan.end[j] as V3,
      w = v3.norm(v3.sub(end, plan.joint[j] as V3));
    return { j, a, u, w, n: v3.norm(v3.cross(u, w)) };
  }), Q = (p: Pose, i: number): Quat => [p.q[i * 4], p.q[i * 4 + 1], p.q[i * 4 + 2], p.q[i * 4 + 3]];
  return p => {
    let most = 0;
    for (const { j, a, u, w, n } of list) { const x = quat.rot(Q(p, a), u), y = quat.rot(Q(p, j), w), z = quat.rot(Q(p, a), n), s = Math.atan2(v3.dot(v3.cross(x, y), z), v3.dot(x, y)); if (s > -2) most = Math.max(most, -s); }
    return most;
  };
}
export function run(c: Case, shapes: Shapes): Report {
  const fall = createFall(c.who.plan, c.deck === undefined ? DECKS.board : c.deck, c.place, shapes), s = c.who.link.start(c.at.world, c.at.root, c.at.board), from = c.ms ?? 0,
    start: Start = { ...s, ms: from, v: c.v, spin: c.spin, seed: c.seed ?? 0 };
  fall.start(start);
  const { body } = fall, plan = c.who.plan, pose = newPose(), open = gaps(plan), wrong = backward(plan), through = pierced(plan), n = plan.balls.length, M = new Float64Array(12), out = new Float64Array(3), sp = new Float64Array(3), car = {} as CarView,
    r: Report = { hit: null, hits: 0, high: 0, far: 0, air: 0, rest: Infinity, spin: 0, gap: 0, strain: 0, backward: 0, car: 0, ground: 0, thing: 0, board: 0, limb: 0, limbs: 0, jump: 0, gained: 0, nan: false, mid: [] }; let within = 0;
  const sunk = (B: Float64Array, b: number): number => {
    const x = B[b * 4], y = B[b * 4 + 1], z = B[b * 4 + 2], h = c.ground(x, z), a = (c.ground(x + 0.1, z) - c.ground(x - 0.1, z)) / 0.2, e = (c.ground(x, z + 0.1) - c.ground(x, z - 0.1)) / 0.2;
    return Math.abs(a) + Math.abs(e) > 2 ? 0 : B[b * 4 + 3] - (y - h) / Math.sqrt(1 + a * a + e * e);
  };
  // what was in the ground in the picture before the fall is given back within 0.4 s, and no fault of it
  open(fall.pose(1, pose)); const first0 = body.balls(), had = Array.from({ length: first0.length / 4 }, (_, b) => Math.max(0, sunk(first0, b))); let t0 = 0, x0 = body.mid[0], z0 = body.mid[2], pushed = -9, was = body.energy(), first = Infinity;
  for (let i = 1; i <= (c.seconds ?? 5) * 120; i++) {
    const t = i / 120, ms = from + i * 1000 / 120; fall.step(ms); fall.pose(1, pose); c.every?.(fall, ms, i); r.mid.push([...fall.mid]); if (!Number.isFinite(fall.mid[0] + fall.mid[1] + fall.mid[2] + pose.q[0])) { r.nan = true; break; }
    if (fall.hit) {
      if (!r.hit) { r.hit = { ...fall.hit }; r.hits = 1; t0 = t; first = Infinity; r.high = 0; x0 = fall.mid[0]; z0 = fall.mid[2]; } else if (fall.hit.way !== 'free' || t < t0 + 0.1) r.hit = { ...r.hit, way: t < t0 + 0.1 ? fall.hit.way : r.hit.way };
      if (t > t0 + 0.7) r.hits++;
    }
    r.high = Math.max(r.high, fall.high); if (first === Infinity && t > t0 + 0.15 && fall.high < 0.45) { first = t; r.air = t - t0; r.far = Math.hypot(fall.mid[0] - x0, fall.mid[2] - z0); }
    if (first === Infinity && t > t0 + 0.15) r.spin = Math.max(r.spin, Math.hypot(...body.turning(sp)));
    r.gap = Math.max(r.gap, open(pose)); r.strain = Math.max(r.strain, body.strain()); r.backward = Math.max(r.backward, wrong(pose));
    const C = body.cars; for (let k = 0; k < C.n; k++) if (C.hit[k] > 0) pushed = t; if (fall.recoil) pushed = t; const now = body.energy(), more = now - was; was = now; if (t - pushed > 0.15 && more > 0) { r.jump = Math.max(r.jump, more); r.gained += more; }
    const B = body.balls(), cars: { kind: CarKind; at: number }[] = [], T = c.place.traffic; if (t > 0.45 && through(B) > 0.025) { within += 1 / 120; r.limbs += 1 / 120; r.limb = Math.max(r.limb, within); } else within = 0;
    if (T) for (let k = 0; k < T.count; k++) if (T.where(k, ms) >= 0 && T.pose(k, ms, car) && Math.hypot(car.x - fall.mid[0], car.z - fall.mid[2]) < 40) cars.push({ kind: car.kind, at: k });
    for (const k of cars) {
      T!.pose(k.at, ms, car); frameOf(car, M);
      for (let b = 0; b < B.length / 4; b++) { const d = B[b * 4 + 3] - distanceTo(shapes[k.kind], M, 0, B[b * 4], B[b * 4 + 1], B[b * 4 + 2], out); if (b < n) r.car = Math.max(r.car, d); else r.board = Math.max(r.board, d); }
    }
    for (let b = 0; b < B.length / 4; b++) {
      const x = B[b * 4], y = B[b * 4 + 1], z = B[b * 4 + 2], q = B[b * 4 + 3], d = sunk(B, b) - had[b] * (1 - smooth(0, 0.4, t));
      if (b < n) r.ground = Math.max(r.ground, d); else r.board = Math.max(r.board, d);
      if (b < n) for (const o of c.things?.(x, z) ?? []) {
        if (o.light && !o.soft) continue; if (o.car) { r.thing = Math.max(r.thing, q - distanceTo(shapes[o.car.kind], o.car.frame, 0, x, y, z, out)); continue; }
        if (shapes.nature && o.covered) continue; if (shapes.nature && o.form) { r.thing = Math.max(r.thing, q - distanceTo(shapes.nature.get(o.form.model)!, o.form.frame, 0, x, y, z, out, o.form.k)); continue; }
        const p = gap(o, x, z), u = y - o.y - o.h, l = p > 0 && u > 0 ? Math.hypot(p, u) : Math.max(p, u); r.thing = Math.max(r.thing, q - l);
      }
    }
    if (fall.still > 0.4) { r.rest = t - 0.4; break; }
  } return r;
}

/* ---------- cases ---------- */
/** The clips know nothing of the road, the game keeps hands and feet out of it before it draws them. Here somebody whose hand is in the ground is lifted out of it. */
function lifted<T extends Pick<Case, 'who' | 'at' | 'ground'>>(c: T): T {
  const { balls } = c.who.link.start(c.at.world, c.at.root, c.at.board); let deep = 0; c.who.plan.balls.forEach((b, i) => { deep = Math.max(deep, b.r - (balls[i * 3 + 1] - c.ground(balls[i * 3], balls[i * 3 + 2])) * 0.98); });
  c.at.root[13] += deep * 1.03; return c;
}
/** Hits from a seeded generator: all cars and characters, 3 to 35 m/s, offsets, angles, poses, leans, grades and banks. */
export function hitCases(crowd: Person[], shapes: Shapes, n: number, seed: number): (Case & { note: string; kind: CarKind; speed: number; off: number })[] {
  const r = rng(seed); return Array.from({ length: n }, (_, k) => {
    const kind = KINDS[k % 3], who = crowd[k % crowd.length], speed = 3 + r() * 32, off = (r() * 2 - 1) * 1.35, vc = 6 + r() * 7, clip = CLIPS[Math.floor(r() * CLIPS.length)], yaw = (r() - 0.5) * 0.8, lean = r() * 2 - 1,
      grade = 0.1 * r() + 0.01, bank = (r() - 0.5) * 0.16, time = r(), g = Math.atan(grade);
    return lifted({ kind, speed, off, note: `#${k} ${who.name} ${clip} ${speed.toFixed(0)} m/s, ${kind} ${vc.toFixed(0)} m/s, ${off.toFixed(2)} m beside, yaw ${yaw.toFixed(2)}`, who,
      place: evenPlace({ grade, bank, car: { kind, x: off, z: shapes[kind].max[2] + 0.75, v: vc } }), ground: (x: number, z: number) => bank * x - grade * z, at: riding(who, clip, time, 0, 0, 0, yaw, lean, g, Math.atan(bank)),
      v: [Math.sin(yaw) * speed, (bank * Math.sin(yaw) - grade * Math.cos(yaw)) * speed, Math.cos(yaw) * speed] as V3, seed: k + seed });
  });
}
export const groundOf = (w: World3, s: number) => {
  const at = { s, d: 0 }; return (x: number, z: number): number => { w.track.projectTo(x, z, at.s, at); return heightAt(w.track, w.land, x, z, at.s, at.d, (w.track.flagsAt(at.s) & TrackFlag.Bridge) !== 0); };
};
/** Falls without a car on the real road: s and d on the road, speed along it and to its right, m/s. */
export function roadCase(w: World3, who: Person, s: number, d: number, v: number, side: number, up: number, clip: string, seed: number, extra: Partial<Case> = {}, traffic: Place['traffic'] = null): Case {
  const t = w.track.at(s), l = 1 / Math.hypot(t.tx, t.tz), x = t.x - t.tz * l * d, z = t.z + t.tx * l * d, yaw = Math.atan2(t.tx, t.tz), h = 0.3;
  return lifted({ who, place: roadPlace(w.track, w.land, w.hazards, traffic, s), ground: groundOf(w, s), things: (a, b) => w.hazards.under(a, b),
    at: riding(who, clip, 0.3, x, w.track.surfaceY(s, d), z, yaw, 0, Math.asin(-t.grade), -Math.atan((w.track.surfaceY(s, d + h) - w.track.surfaceY(s, d - h)) / (2 * h))),
    v: [t.tx * v - t.tz * l * side, t.ty * v + up, t.tz * v + t.tx * l * side] as V3, seed, ...extra });
}
/** Hits by cars of the real traffic on the real road. */
export function trafficCases(w: World3, crowd: Person[], shapes: Shapes, n: number, seed: number): (Case & { note: string; s: number; speed: number })[] {
  const r = rng(seed), T = createTraffic(w.track, seed, 2), car = {} as CarView, out: (Case & { note: string; s: number; speed: number })[] = [];
  while (out.length < n) {
    const ms = Math.floor((20 + r() * 200) * 120) * 1000 / 120, i = Math.floor(r() * T.count), s = T.where(i, ms); if (s < 120 || s > w.track.length - 80 || !T.pose(i, ms, car)) continue;
    const who = crowd[out.length % crowd.length], speed = 3 + r() * 30, side = (r() - 0.5) * 6, off = (r() * 2 - 1) * 1.3, at = s - shapes[car.kind].max[2] - 0.7, d = Math.max(-3.7, Math.min(3.7, car.d + off)), k = out.length;
    out.push({ ...roadCase(w, who, at, d, speed, side, 0, CLIPS[Math.floor(r() * CLIPS.length)], k + seed, { ms }, T), s: at, speed,
      note: `#${k} ${who.name} ${speed.toFixed(0)} m/s at s ${at.toFixed(0)} d ${d.toFixed(1)}, ${car.kind} ${car.speed.toFixed(0)} m/s, ${off.toFixed(1)} m beside` });
  } return out;
}
/** Metres that the middle of somebody is beyond the face of a rail or parapet, where there is one; negative = on the road's side. */
export function pastRail(w: World3, x: number, z: number, s: number): number {
  const q = w.track.projectTo(x, z, s, { s, d: 0 }), f = w.track.flagsAt(q.s), bridge = (f & TrackFlag.Bridge) !== 0;
  return bridge || (f & (q.d < 0 ? TrackFlag.RailLeft : TrackFlag.RailRight)) !== 0 ? Math.abs(q.d) - w.track.halfWidth(q.s, q.d) - fenceAt(w.track, q.s, bridge) : -9;
}
