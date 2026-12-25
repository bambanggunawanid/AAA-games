/** A body that falls: thirteen rigid parts on joints that bend the way joints do, and the board as a fourteenth. Pure and deterministic, 120 steps a second.
 *
 *  Method: position based dynamics of rigid bodies (Müller et al. 2020) in small substeps, more of them while a car is close or a limb is fast. The joints form a tree, so all of them, their limits and
 *  what the body rests on or runs into are solved together in one sweep from hands and feet to the hips and back: a blow goes through the whole body at once, and nothing comes apart.
 *  The turn of a part is its turn from the rest pose of the rig, so every rig works and all limits read like anatomy.
 *
 *  Who: a Plan (measured by src/engine/parts.ts, PLAN until then) and a Deck (deckOf()). Where: a Place (src/game/place.ts) and the Shapes of the cars (src/game/shapes.ts), whose poses at the
 *  beginning and at the end of each step come from place.traffic. In what pose: Start, taken from the drawn bones, or standing(). What comes out: pose(f, out) between the last two steps, and what
 *  happened in the last step: touches (after a moment without contact), scrape (what drags most), met (light things run over).
 *  This file is only physics. What a hit by a car should look like, what his muscles do and when he has had enough is the business of src/game/fall.ts, and that is what the game talks to. */
import type { CarView } from './types.ts';
import { clamp, clamp01, hash, lerp, smooth } from './math.ts';
import { gap, type Solid } from './obstacles.ts';
import type { Fence, Place } from './place.ts';
import { distanceTo, frameOf, type Shape, type Shapes } from './shapes.ts';
import { DT, G } from './tuning.ts';

export type P3 = readonly [number, number, number];
export const PART = { pelvis: 0, chest: 1, head: 2, upper_l: 3, fore_l: 4, upper_r: 5, fore_r: 6, thigh_l: 7, calf_l: 8, foot_l: 9, thigh_r: 10, calf_r: 11, foot_r: 12, board: 13 } as const;
export const PARTS = 13, PARENT: readonly number[] = [-1, 0, 1, 1, 3, 1, 5, 0, 7, 8, 0, 10, 11];

/** A round spot of the skin that touches things. `on`: the bone it rides on, for whoever has bones. */
export interface Ball { part: number; at: P3; r: number; on: string; /** Rolls along the foot and hardly across it. */ wheel?: boolean }
/** One character in the rest pose of its rig: metres, facing +Z, his left at +X. Plain data; src/engine/parts.ts measures it, PLAN stands in until then. */
export interface Plan {
  /** Where each part hangs on its parent (for the pelvis the root of its bone) and where it ends: hands at the knuckles, feet at the toes, the head at the crown. */
  joint: readonly P3[]; end: readonly P3[];
  balls: readonly Ball[];
  /** Pairs of balls with skin between them. */
  rods: readonly (readonly [number, number])[];
  /** Part and two of its balls: what has to keep out of each other. Trunk low and high, left then right, the skull; then for each side upper arm, forearm, hand, thigh, calf, foot; the neck, both shoulders from the chest up, and the back of the head where there is one. */
  limbs: readonly (readonly [number, number, number])[];
  mass: number;
  /** A braid on the head: where it is fixed, its joints, its tip, and how thick it is there. */
  tail?: readonly Slice[];
}
/** A round slice of somebody: its middle and its radius. */
export interface Slice { p: P3; r: number }
/** What has to be measured on a character. Pairs are left and right; the trunk is cut at the hips, the waist, the chest and the shoulders, each cut as two balls side by side. */
export interface Measures {
  pelvis: P3; waist: P3; neck: P3; crown: P3;
  shoulder: readonly P3[]; elbow: readonly P3[]; wrist: readonly P3[]; knuckle: readonly P3[]; hip: readonly P3[]; knee: readonly P3[]; ankle: readonly P3[];
  trunk: readonly (Slice & { w: number })[]; head: readonly Slice[]; throat: Slice;
  /** Slices down each limb: shoulder and upper arm; elbow, forearm, wrist, knuckles, finger tips; three of the thigh; knee, two of the calf, ankle; heel and toes. */
  upper: readonly Slice[][]; fore: readonly Slice[][]; thigh: readonly Slice[][]; calf: readonly Slice[][]; foot: readonly Slice[][];
  /** Tips of the other fingers with their bones. */
  fingers: readonly (Slice & { on: string })[][];
  /** Height of what is strapped under the soles, 0 = nothing. */
  skates?: number;
  tail?: readonly Slice[];
}

const add = (a: P3, b: P3): P3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]], sub = (a: P3, b: P3): P3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]], mul = (a: P3, k: number): P3 => [a[0] * k, a[1] * k, a[2] * k],
  mix = (a: P3, b: P3, t: number): P3 => add(mul(a, 1 - t), mul(b, t));
const dot = (a: P3, b: P3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2], cross = (a: P3, b: P3): P3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  unit = (a: P3): P3 => mul(a, 1 / (Math.hypot(a[0], a[1], a[2]) || 1));

export function makePlan(m: Measures): Plan {
  const balls: Ball[] = [], rods: [number, number][] = [], limbs: [number, number, number][] = [], put = (part: number, s: Slice, on: string) => balls.push({ part, at: s.p, r: s.r, on }) - 1,
    chain = (...i: number[]) => { for (let k = 1; k < i.length; k++) rods.push([i[k - 1], i[k]]); };
  const { pelvis, chest, head } = PART, [low, mid, high, top] = m.trunk, at = (c: Slice & { w: number }, s: number): Slice => ({ p: add(c.p, [c.w * s, 0, 0]), r: c.r }), upper: number[] = [], hips: number[] = [], tops: [number, number, number][] = [];
  for (const s of [1, -1]) {                                   // two columns of balls up the trunk
    const h = at(low, s), w = at(mid, s), a = put(pelvis, h, 'pelvis'), b = put(pelvis, { p: mix(h.p, w.p, 0.5), r: (h.r + w.r) / 2 }, 'spine_01'), c = put(chest, w, 'spine_03'), d = put(chest, at(high, s), 'spine_03'),
      e = put(chest, at(top, s), 'spine_03');
    chain(a, b, c, d, e); hips.push(a); upper.push(e); limbs.push([pelvis, a, b], [chest, c, d]); tops.push([chest, d, e]);
  }
  for (let k = 0; k < 5; k++) rods.push([k, k + 5]);
  const throat = put(head, m.throat, 'neck_01'), skull = m.head.map(h => put(head, h, 'head')); chain(throat, ...skull); limbs.push([head, skull[0], skull[1]]);
  for (let i = 0; i < 2; i++) {
    const k = i ? 'r' : 'l', U = PART.upper_l + i * 2, F = U + 1, T = PART.thigh_l + i * 3, C = T + 1, O = T + 2, bones = (part: number, l: readonly Slice[], ...on: string[]) => l.map((s, n) => put(part, s, `${on[Math.min(n, on.length - 1)]}_${k}`));
    const u = bones(U, m.upper[i], 'upperarm'), f = bones(F, m.fore[i], 'lowerarm', 'lowerarm', 'lowerarm', 'middle_01', 'middle_03'), t = bones(T, m.thigh[i], 'thigh'), c = bones(C, m.calf[i], 'calf'), o = bones(O, m.foot[i], 'foot', 'ball');
    chain(upper[i], ...u, ...f); chain(hips[i], ...t, ...c); rods.push([c[3], o[0]], [c[3], o[1]], [o[0], o[1]]); limbs.push([U, u[0], u[1]], [F, f[0], f[2]], [F, f[2], f[4]], [T, t[0], t[2]], [C, c[0], c[3]], [O, o[0], o[1]]);
    for (const s of m.fingers[i]) rods.push([f[2], put(F, s, s.on)]);
    if (m.skates) { const r = 0.036, y = m.foot[i][0].p[1] - m.foot[i][0].r - m.skates + r, [x, , z] = m.ankle[i]; const w = [put(O, { p: [x, y, z - 0.09], r }, `foot_${k}`), put(O, { p: [x, y, z + 0.17], r }, `foot_${k}`)] as [number, number]; rods.push(w); for (const n of w) balls[n] = { ...balls[n], wheel: true }; }
  }
  limbs.push([head, throat, skull[0]], ...tops, ...skull.slice(2).flatMap((back): [number, number, number][] => [[head, skull[1], back], [head, back, skull[0]]]));
  return {
    joint: [m.pelvis, m.waist, m.neck, m.shoulder[0], m.elbow[0], m.shoulder[1], m.elbow[1], m.hip[0], m.knee[0], m.ankle[0], m.hip[1], m.knee[1], m.ankle[1]],
    end: [m.waist, m.neck, m.crown, m.elbow[0], m.knuckle[0], m.elbow[1], m.knuckle[1], m.knee[0], m.ankle[0], m.foot[0][1].p, m.knee[1], m.ankle[1], m.foot[1][1].p], balls, rods, limbs, mass: 75, tail: m.tail,
  };
}
const both = (x: number, y: number, z: number): readonly P3[] => [[x, y, z], [-x, y, z]], pairs = (...l: [number, number, number, number][]): Slice[][] => [1, -1].map(s => l.map(([x, y, z, r]) => ({ p: [x * s, y, z] as const, r })));
/** Somebody of middle size, for tests and until the models are there. */
export const PLAN: Plan = makePlan({
  pelvis: [0, 0.843, -0.238], waist: [0, 0.994, -0.245], neck: [0, 1.425, -0.048], crown: [0, 1.72, 0.03], shoulder: both(0.203, 1.277, -0.105), elbow: both(0.394, 1.111, -0.164), wrist: both(0.545, 0.937, -0.016),
    knuckle: both(0.604, 0.855, 0.057), hip: both(0.113, 0.835, -0.25), knee: both(0.176, 0.53, 0.057), ankle: both(0.262, 0.094, -0.066),
  trunk: [{ p: [0, 0.843, -0.235], w: 0.03, r: 0.15 }, { p: [0, 1.055, -0.2], w: 0.03, r: 0.138 }, { p: [0, 1.234, -0.11], w: 0.05, r: 0.125 }, { p: [0, 1.32, -0.1], w: 0.09, r: 0.09 }],
    head: [{ p: [0, 1.53, 0.01], r: 0.105 }, { p: [0, 1.61, 0.01], r: 0.115 }], throat: { p: [0, 1.425, -0.045], r: 0.07 },
  upper: pairs([0.21, 1.27, -0.107, 0.066], [0.302, 1.191, -0.136, 0.06]),
    fore: pairs([0.394, 1.111, -0.164, 0.05], [0.47, 1.024, -0.09, 0.043], [0.545, 0.937, -0.016, 0.034], [0.604, 0.855, 0.057, 0.044], [0.622, 0.789, 0.084, 0.028]), fingers: [[], []],
  thigh: pairs([0.12, 0.798, -0.213, 0.098], [0.139, 0.707, -0.121, 0.094], [0.158, 0.615, -0.03, 0.089]),
    calf: pairs([0.176, 0.53, 0.057, 0.082], [0.204, 0.39, 0.018, 0.072], [0.231, 0.251, -0.022, 0.064], [0.259, 0.111, -0.061, 0.055]), foot: pairs([0.255, 0.05, -0.1, 0.045], [0.275, 0.043, 0.12, 0.038]),
});

/** What lies under the feet, in the frame of its model: origin on the road between the wheels, front +Z. Wheels roll along and hardly across. */
export interface Deck { mass: number; mid: P3; half: P3; balls: readonly { at: P3; r: number; wheel?: boolean }[] }
function makeDeck(mass: number, w: number, l0: number, l1: number, y0: number, y1: number, wheels: boolean): Deck {
  const r = Math.max(0.012, (y1 - y0) / 2), y = (y0 + y1) / 2, balls: { at: P3; r: number; wheel?: boolean }[] = [];
  for (const s of [1, -1]) {
    for (const [x, z] of [[1, 0.62], [1, 0], [0.62, 0.93]] as const) for (const e of [1, -1]) if (z || e > 0) balls.push({ at: [s * (x * w - r), y, e > 0 ? z * l1 - (z > 0.9 ? r : 0) : z * l0 + (z > 0.9 ? r : 0)], r });
    if (wheels) for (const z of [0.33, -0.33]) balls.push({ at: [s * 0.107, 0.036, z], r: 0.036, wheel: true });
  }
  balls.push({ at: [0, y, l1 - r], r }, { at: [0, y, l0 + r], r }); return { mass, mid: [0, wheels ? y - 0.02 : y, 0], half: [w, (y1 - (wheels ? 0 : y0)) / 2, (l1 - l0) / 2], balls };
}
export const DECKS = { board: makeDeck(3.6, 0.122, -0.47, 0.47, 0.094, 0.123, true), jet: makeDeck(6, 0.128, -0.56, 0.47, 0.1, 0.21, true), hover_a: makeDeck(5, 0.158, -0.53, 0.527, 0.287, 0.375, false),
  hover_b: makeDeck(8, 0.203, -0.524, 0.525, 0.218, 0.352, false) };
/** The deck of a rider, null for wheel shoes, which stay on his feet. */
export const deckOf = (gear: number, who: number): Deck | null => (gear === 1 ? null : gear === 2 ? DECKS.jet : gear === 3 ? (who === 7 ? DECKS.hover_b : DECKS.hover_a) : DECKS.board);

/** Where every part is: the world place of its joint (for the board: of its origin) and its turn from the rest pose. Thirteen parts, then the board. `tail`: the points of a braid, for those who have one. */
export interface Pose { p: Float64Array; q: Float64Array; tail?: Float64Array }
export const newPose = (): Pose => { const q = new Float64Array((PARTS + 1) * 4); for (let i = 3; i < q.length; i += 4) q[i] = 1; return { p: new Float64Array((PARTS + 1) * 3), q }; };
/** The rest pose of a plan put somewhere with its board below: for tests, for a server without pictures, for riders whom nobody draws. `turn` is the quaternion of the whole figure, `high` how far the
 *  soles are above (x, y, z). */
export function standing(plan: Plan, x: number, y: number, z: number, turn: readonly number[] = [0, 0, 0, 1], high = 0.113, o: Pose = newPose()): Pose {
  const u: P3 = [turn[0], turn[1], turn[2]], turned = (p: P3): P3 => { const t = mul(cross(u, p), 2); return add(add(p, mul(t, turn[3])), cross(u, t)); };
  for (let i = 0; i <= PARTS; i++) { o.p.set(add([x, y, z], i < PARTS ? turned(add(plan.joint[i], [0, high, 0])) : [0, 0, 0]), i * 3); o.q.set(turn, i * 4); } return o;
}
export interface Start {
  at: Pose; ms: number;
  /** Speed of the whole body, and its spin about its middle in rad/s. */
  v: P3; spin?: P3;
  /** Where the balls of the plan are right now, three numbers each, if the caller knows it better than the rest pose does (bent wrists, a raised collar bone). */
  balls?: ArrayLike<number>;
  /** The board, if it does something else than the rider. */
  board?: { v: P3; spin?: P3 };
  /** Any number: no two falls hold their arms in the same way. */
  seed?: number;
}
export type On = 'ground' | 'fence' | 'thing' | 'car';
/** Something touched something: a part (13 = the board) after a moment without contact. */
export interface Touch { part: number; on: On; /** m/s into it. */ hard: number; /** m/s along it. */ slip: number; x: number; y: number; z: number; nx: number; ny: number; nz: number; thing: Solid | null; fence: Fence['stuff'] | null; car: number }
/** The place that drags most on something right now, for dust, sparks and a scraping sound. `slip` is 0 when nothing does. */
export interface Scrape { on: On; slip: number; press: number; x: number; y: number; z: number }

const RAD = Math.PI / 180, B = PARTS, N = PARTS + 1, ONS: readonly On[] = ['ground', 'fence', 'thing', 'car'], GROUND = 0, FENCE = 1, THING = 2, CAR = 3;
/** Share of the weight, and where along the part its middle is. */
const SHARE = [0.155, 0.3, 0.075, 0.027, 0.022, 0.027, 0.022, 0.13, 0.043, 0.0145, 0.13, 0.043, 0.0145], MIDDLE = [0, 0, 0, 0.44, 0.62, 0.44, 0.62, 0.42, 0.43, 0.5, 0.42, 0.43, 0.5];
const SOCKETS = [1, 2, 3, 5, 7, 9, 10, 12], HINGES = [4, 6, 8, 11], FLEX = [2 * RAD, 146 * RAD];
/** Strength of the muscles in N m per rad, by part: waist, neck, shoulders, elbows, hips, knees, ankles. All swing at about 10 rad/s with what hangs on them: quick enough to curl up in the air, too slow to flap. */
const PULL = [0, 150, 18, 28, 9, 28, 9, 90, 32, 2.5, 90, 32, 2.5];
/** Metres between the points at which the ground is asked for, how many are kept, and from how many metres of difference between neighbours on the ground ends there. */
const MESH = 0.25, KEEP = 64, EDGE = 1.2;
/** Things stand in the ground, on a slope this far below their own zero. */
const ROOTS = 4;
const MOST = 160, CARS = 3;                                    // contacts in a substep, cars at a time
/** How hard contacts hold against how heavy he is, and limits against how hard he is to turn; the most that a hinge is straightened in one substep, rad;
 *  the speed along a surface below which a spot may stick to it, m/s. */
const FIRM = 4e4, TIGHT = 600, STIFF = 0.12, GRIP = 0.4;
/** Old errors must not become speed: at most so fast a limit turns a joint back, rad/s (faster the farther it is beyond), and so fast somebody gets out of a car or of anything else, m/s, on top of stopping what still comes closer. */
const BACK = 5, OUT_CAR = 6, OUT_REST = 3;
/** Cars keep this much more distance, because here and there clothes and boots stand out from the balls, m. */
const CLOTH = 0.015;
/** A braid: how often it is reckoned in a step, what it swallows of its swing, 1/s, and how sharply it bends where it grows out of the head and at its joints (cosines). */
const LOCKS = 3, LAZY = 7, BENDS = [-0.45, 0.35] as const;

export type Body = ReturnType<typeof createBody>;
/** `plan` and `deck` say who falls, `place` where, `shapes` what cars are like. Everything is allocated here; stepping allocates nothing. */
export function createBody(plan: Plan, deck: Deck | null, place: Place, shapes: Shapes) {
  const f64 = (n: number) => new Float64Array(n), X = f64(N * 3), Q = f64(N * 4), V = f64(N * 3), W = f64(N * 3), X0 = f64(N * 3), Q0 = f64(N * 4), V0 = f64(N * 3), W0 = f64(N * 3), U = f64(N * 3), AX = f64(N * 3), IM = f64(N),
    IT = f64(N), IA = f64(N), T = f64(24), OUT = f64(3);
  const middle: P3[] = [], hang: P3[] = [], parts = deck ? N : PARTS, was = newPose(), now = newPose(), laid = newPose(), mass = f64(N); let total = 0;

  /* ---------- the plan as masses, joints and balls ---------- */
  const sum = SHARE.reduce((a, b) => a + b);
  for (let i = 0; i < PARTS; i++) {
    const own = plan.balls.filter(b => b.part === i), long = sub(plan.end[i], plan.joint[i]), L = Math.hypot(...long), r = own.reduce((a, b) => a + b.r, 0) / own.length, m = plan.mass * SHARE[i] / sum;
    let c: P3 = mix(plan.joint[i], plan.end[i], MIDDLE[i]);
    if (i < 3) { let v = 0; c = [0, 0, 0]; for (const b of own) { v += b.r ** 3; c = add(c, mul(b.at, b.r ** 3)); } c = mul(c, 1 / v); }
    const across = m * (3 * r * r + L * L) / 12, axial = Math.max(m * r * r / 2, across * 0.2); mass[i] = m; total += m; IM[i] = 1 / m; IT[i] = 1 / across; IA[i] = 1 / axial; AX.set(unit(long), i * 3); middle.push(c);
    hang.push(sub(plan.joint[i], c));
  }
  {
    const d = deck ?? DECKS.board, [w, h, l] = d.half; mass[B] = d.mass; IM[B] = 1 / d.mass; IT[B] = 1 / (d.mass * (h * h + l * l) / 3); IA[B] = 1 / (d.mass * (w * w + h * h) / 3); AX.set([0, 0, 1], B * 3); middle.push(d.mid);
    hang.push(mul(d.mid, -1));
  }
  const order = plan.balls.map((_, i) => i).sort((a, b) => plan.balls[a].part - plan.balls[b].part || a - b), NB = order.length, nb = NB + (deck?.balls.length ?? 0), slot = new Int32Array(NB), BL = f64(nb * 3), BR = f64(nb),
    BW = new Uint8Array(nb), FROM = new Int32Array(N + 1), REACH = f64(N), usual = f64(nb * 3);
  order.forEach((k, i) => { const b = plan.balls[k]; slot[k] = i; BR[i] = b.r; BW[i] = b.wheel ? 1 : 0; usual.set(sub(b.at, middle[b.part]), i * 3); });
  deck?.balls.forEach((b, i) => { BR[NB + i] = b.r; BW[NB + i] = b.wheel ? 1 : 0; usual.set(sub(b.at, deck.mid), (NB + i) * 3); });
  for (let p = 0, i = 0; p <= N; p++) { while (i < NB && plan.balls[order[i]].part < p) i++; FROM[p] = p === N ? nb : i; }
  /** Rods between balls, for what is small enough to slip between two of them, the mirror of a van: part it counts for, both ends, radius and half length. */
  const rods = plan.rods.map(([a, b]) => {
    const p = plan.balls[a].part, q = plan.balls[b].part, swap = q < p;
    return { p: Math.min(p, q), a: slot[swap ? b : a], b: slot[swap ? a : b], r: (plan.balls[a].r + plan.balls[b].r) / 2, half: Math.hypot(...sub(plan.balls[a].at, plan.balls[b].at)) / 2 };
  });
  const NR = rods.length, RP = Int32Array.from(rods, r => r.p), RA = Int32Array.from(rods, r => r.a), RB = Int32Array.from(rods, r => r.b), RR = Float64Array.from(rods, r => r.r), RH = Float64Array.from(rods, r => r.half),
    PB = Int32Array.from(order, k => plan.balls[k].part), GAP = f64(nb);
  /** Joints: anchors in parent and child; for sockets the turn that brings the bone to the middle of the cone it may move in, that middle and two directions across it, the half angles, the twist;
   *  for hinges both axes and bones. */
  const LA = f64(PARTS * 3), LB = f64(PARTS * 3), CONE = f64(PARTS * 13), HALF = f64(PARTS * 2), NEVER = f64(PARTS), TWIST = f64(PARTS), OVER = f64(PARTS * 2), HA = f64(PARTS * 12), AIM = f64(PARTS * 4), BENT = f64(PARTS);
  const bone = (i: number): P3 => unit(sub(plan.end[i], plan.joint[i])), tip = (d: P3, a: number): P3 => [d[0], d[1] * Math.cos(a) - d[2] * Math.sin(a), d[1] * Math.sin(a) + d[2] * Math.cos(a)];      // forward and down by the angle a
  const cone = (i: number, c: P3, up: P3, h1: number, h2: number, twist: number, aim: P3) => {
    const b = bone(i), z = unit(c), x = unit(sub(up, mul(z, dot(up, z)))), y = cross(z, x), turn = (g: P3) => { const w = cross(b, g), k = 1 + dot(b, g), l = 1 / Math.hypot(...w, k); return [w[0] * l, w[1] * l, w[2] * l, k * l]; };
    CONE.set([...turn(z), ...z, ...x, ...y], i * 13); HALF.set([h1 * RAD, h2 * RAD], i * 2); NEVER[i] = Math.cos(Math.min(h1, h2) * RAD); TWIST[i] = twist * RAD; AIM.set(turn(unit(aim)), i * 4);
  };
  {
    const chest = bone(1); cone(1, tip(chest, 2 * RAD), [0, 0, 1], 45, 30, 35, tip(chest, 14 * RAD)); cone(2, tip([0, 1, 0], 4 * RAD), [0, 0, 1], 55, 40, 75, tip(bone(2), 14 * RAD));
    for (const s of [1, -1]) {
      const a = s > 0 ? 3 : 5, t = s > 0 ? 7 : 10; cone(a, [0.6 * s, 0, 0.8], [0, 1, 0], 100, 85, 95, [0.42 * s, -0.3, 0.86]); cone(t, [0.17 * s, -0.607, 0.776], [0, 0.78, 0.62], 76, 40, 45, [0.2 * s, -0.55, 0.81]);
      cone(t + 2, tip(bone(t + 2), 25 * RAD), [0, 0.6, 0.8], 38, 28, 22, tip(bone(t + 2), 14 * RAD));
    }
    for (const i of HINGES) {
      const u = bone(PARENT[i]), [, e, w] = plan.limbs[i === 4 ? 6 : 12], f = i === 4 || i === 6 ? unit(sub(plan.balls[w].at, plan.balls[e].at)) : bone(i); HA.set([...unit(cross(u, f)), 0, 0, 0, ...u, ...f], i * 12);
      BENT[i] = i === 4 || i === 6 ? 100 * RAD : 72 * RAD;
    }
  }
  const HINGE0 = HA.slice(), limbs = plan.limbs, NL = limbs.length, PAIRS: [number, number][] = [];
  for (const s of [5, 11]) { for (const h of [s + 1, s + 2]) for (const o of [0, 1, 2, 3, 4, 8, 14, 17, 18, 19]) PAIRS.push([h, o]); PAIRS.push([s, 4], [s + 3, 1], [s + 3, 3], [s + 4, s === 5 ? 14 : 8], [s + 5, s === 5 ? 15 : 9], [s + 2, 9], [s + 2, 15]); }
  PAIRS.push([6, 12], [6, 13], [7, 12], [7, 13], [8, 14], [9, 15], [10, 16]);
  for (let o = 20; o < NL; o++) for (const h of [6, 7, 12, 13]) PAIRS.push([h, o]); for (const l of [9, 10, 15, 16]) for (const o of [0, 1, 2, 3, 18, 19]) PAIRS.push([l, o]);
  const NP = PAIRS.length, PE = Int32Array.from(PAIRS, p => p[0]), PF = Int32Array.from(PAIRS, p => p[1]), LP = Int32Array.from(limbs, l => l[0]), L0 = Int32Array.from(limbs, l => slot[l[1]]),
    L1 = Int32Array.from(limbs, l => slot[l[2]]), LONG = f64(NL), SLACK = f64(NP), LIVE = new Int32Array(NP), SEG = f64(NL * 6 + 6);
  let live = 0;

  /* ---------- small tools; results go into T ---------- */
  /** Vector (x, y, z) of part b in the world. */
  function rot(b: number, x: number, y: number, z: number, o: number): void {
    const k = b * 4, a = Q[k], c = Q[k + 1], d = Q[k + 2], w = Q[k + 3], tx = 2 * (c * z - d * y), ty = 2 * (d * x - a * z), tz = 2 * (a * y - c * x); T[o] = x + w * tx + c * tz - d * ty; T[o + 1] = y + w * ty + d * tx - a * tz;
    T[o + 2] = z + w * tz + a * ty - c * tx;
  }
  function unrot(b: number, x: number, y: number, z: number, o: number): void {
    const k = b * 4, a = -Q[k], c = -Q[k + 1], d = -Q[k + 2], w = Q[k + 3], tx = 2 * (c * z - d * y), ty = 2 * (d * x - a * z), tz = 2 * (a * y - c * x); T[o] = x + w * tx + c * tz - d * ty;
    T[o + 1] = y + w * ty + d * tx - a * tz; T[o + 2] = z + w * tz + a * ty - c * tx;
  }
  /** How easily it moves along the unit vector n at the offset r from its middle. */
  function gives(b: number, nx: number, ny: number, nz: number, rx: number, ry: number, rz: number): number {
    const cx = ry * nz - rz * ny, cy = rz * nx - rx * nz, cz = rx * ny - ry * nx, i = b * 3, c = U[i] * cx + U[i + 1] * cy + U[i + 2] * cz; return IM[b] + IT[b] * (cx * cx + cy * cy + cz * cz) + (IA[b] - IT[b]) * c * c;
  }
  /** Turns part b by its answer to the angular push t. */
  function twist(b: number, tx: number, ty: number, tz: number): void {
    const i = b * 3, k = b * 4, t = IT[b], c = (IA[b] - t) * (U[i] * tx + U[i + 1] * ty + U[i + 2] * tz), ax = (t * tx + c * U[i]) / 2, ay = (t * ty + c * U[i + 1]) / 2, az = (t * tz + c * U[i + 2]) / 2, x = Q[k], y = Q[k + 1],
      z = Q[k + 2], w = Q[k + 3];
    Q[k] = x + ax * w + ay * z - az * y; Q[k + 1] = y - ax * z + ay * w + az * x; Q[k + 2] = z + ax * y - ay * x + az * w; Q[k + 3] = w - ax * x - ay * y - az * z;
  }
  function push(b: number, px: number, py: number, pz: number, rx: number, ry: number, rz: number): void {
    const i = b * 3, m = IM[b]; X[i] += px * m; X[i + 1] += py * m; X[i + 2] += pz * m; twist(b, ry * pz - rz * py, rz * px - rx * pz, rx * py - ry * px);
  }
  function spin(b: number, tx: number, ty: number, tz: number): void {
    const i = b * 3, t = IT[b], c = (IA[b] - t) * (U[i] * tx + U[i + 1] * ty + U[i + 2] * tz); W[i] += t * tx + c * U[i]; W[i + 1] += t * ty + c * U[i + 1]; W[i + 2] += t * tz + c * U[i + 2];
  }
  function kick(b: number, px: number, py: number, pz: number, rx: number, ry: number, rz: number): void {
    const i = b * 3, m = IM[b]; V[i] += px * m; V[i + 1] += py * m; V[i + 2] += pz * m; spin(b, ry * pz - rz * py, rz * px - rx * pz, rx * py - ry * px);
  }
  const tidy = (b: number) => {
    const k = b * 4, l = 1 / Math.sqrt(Q[k] * Q[k] + Q[k + 1] * Q[k + 1] + Q[k + 2] * Q[k + 2] + Q[k + 3] * Q[k + 3]); Q[k] *= l; Q[k + 1] *= l; Q[k + 2] *= l; Q[k + 3] *= l; rot(b, AX[b * 3], AX[b * 3 + 1], AX[b * 3 + 2], 0);
    U[b * 3] = T[0]; U[b * 3 + 1] = T[1]; U[b * 3 + 2] = T[2];
  };
  /** Child j turned against its parent into T[16..19]. */
  function between(p: number, j: number): void {
    const a = p * 4, b = j * 4, x = -Q[a], y = -Q[a + 1], z = -Q[a + 2], w = Q[a + 3], e = Q[b], f = Q[b + 1], g = Q[b + 2], h = Q[b + 3]; T[16] = w * e + x * h + y * g - z * f; T[17] = w * f - x * g + y * h + z * e;
    T[18] = w * g + x * f - y * e + z * h; T[19] = w * h - x * e - y * f - z * g;
  }

  /* ---------- joints ---------- */
  /** What is beyond the limits at the start, or a little in the ground, is given back slowly. */
  let give = 0; const SUNK = f64(nb);
  /** By how much shoulder, hip and waist have given way, rad, because a limb still hangs in the air while he lies there limp. */
  const YIELD = f64(PARTS);
  /** How a socket stands, measured from the middle of its cone: the direction of the bone into T[12..14], angle off the middle and the most it may be into T[8], T[9], twist into T[10]. */
  function swing(j: number): void {
    const k = j * 13; between(PARENT[j], j);
    const a = -CONE[k], b = -CONE[k + 1], c = -CONE[k + 2], d = CONE[k + 3], e = T[16], f = T[17], g = T[18], h = T[19], x = h * a + e * d + f * c - g * b, y = h * b - e * c + f * d + g * a, z = h * c + e * b - f * a + g * d,
      w = h * d - e * a - f * b - g * c;
    const cx = CONE[k + 4], cy = CONE[k + 5], cz = CONE[k + 6], tx = 2 * (y * cz - z * cy), ty = 2 * (z * cx - x * cz), tz = 2 * (x * cy - y * cx), dx = cx + w * tx + y * tz - z * ty, dy = cy + w * ty + z * tx - x * tz,
      dz = cz + w * tz + x * ty - y * tx, cos = dx * cx + dy * cy + dz * cz;
    T[12] = dx; T[13] = dy; T[14] = dz; T[8] = 0; T[9] = 1;
    if (cos < NEVER[j]) {
      const u = dx * CONE[k + 7] + dy * CONE[k + 8] + dz * CONE[k + 9], v = dx * CONE[k + 10] + dy * CONE[k + 11] + dz * CONE[k + 12], l = Math.sqrt(u * u + v * v) || 1e-9, p = u / l / HALF[j * 2], q = v / l / HALF[j * 2 + 1];
      T[8] = Math.atan2(l, cos); T[9] = 1 / Math.sqrt(p * p + q * q);
    }
    const t = 2 * Math.atan2(x * cx + y * cy + z * cz, w); T[10] = t > Math.PI ? t - 2 * Math.PI : t < -Math.PI ? t + 2 * Math.PI : t;
  }
  /** What the limits of a joint ask for right now, as stiff springs between child and parent: their directions add up in K (upper half of a symmetric matrix), the wanted turn times the stiffness in KE. */
  const K = f64(6), KE = f64(3); let bound = false, again = false;
  function hold(j: number, x: number, y: number, z: number, angle: number): void {
    const p = PARENT[j] * 3, i = j * 3, came = again ? 0 : Math.max(0, ((W0[i] - W0[p]) * x + (W0[i + 1] - W0[p + 1]) * y + (W0[i + 2] - W0[p + 2]) * z) * (angle < 0 ? 1 : -1)), most = (came + BACK + 25 * Math.abs(angle)) * beat;
    angle = clamp(angle, -most, most); bound = true; K[0] += TIGHT * x * x; K[1] += TIGHT * x * y; K[2] += TIGHT * x * z; K[3] += TIGHT * y * y; K[4] += TIGHT * y * z; K[5] += TIGHT * z * z; const e = TIGHT * angle;
    KE[0] += e * x; KE[1] += e * y; KE[2] += e * z; }
  function socket(j: number): void {
    const p = PARENT[j], k = j * 13; swing(j); const dx = T[12], dy = T[13], dz = T[14], over = T[8] - T[9] - OVER[j * 2] * give - YIELD[j], t = T[10], most = TWIST[j] + OVER[j * 2 + 1] * give + YIELD[j];
    if (over > 0) {
      const cx = CONE[k + 4], cy = CONE[k + 5], cz = CONE[k + 6], ax = cy * dz - cz * dy, ay = cz * dx - cx * dz, az = cx * dy - cy * dx, n = 1 / (Math.sqrt(ax * ax + ay * ay + az * az) || 1e-9); rot(p, ax * n, ay * n, az * n, 4);
      hold(j, T[4], T[5], T[6], -over);
    }
    // the twist follows turns about the line halfway between the bone and the middle of the cone, not about the bone itself
    if (t > most || t < -most) {
      const mx = CONE[k + 4] + dx, my = CONE[k + 5] + dy, mz = CONE[k + 6] + dz, l = Math.max(0.2, Math.sqrt(mx * mx + my * my + mz * mz)); rot(p, mx / l, my / l, mz / l, 4); hold(j, T[4], T[5], T[6], (t > 0 ? most - t : -most - t) * l / 2);
    }
  }
  /** Angle of a hinge into T[12], its axis into T[9..11]. */
  function flexion(j: number): void {
    const p = PARENT[j], k = j * 12; rot(p, HA[k], HA[k + 1], HA[k + 2], 9); rot(p, HA[k + 6], HA[k + 7], HA[k + 8], 0); rot(j, HA[k + 9], HA[k + 10], HA[k + 11], 3);
    T[12] = Math.atan2((T[1] * T[5] - T[2] * T[4]) * T[9] + (T[2] * T[3] - T[0] * T[5]) * T[10] + (T[0] * T[4] - T[1] * T[3]) * T[11], T[0] * T[3] + T[1] * T[4] + T[2] * T[5]);
  }
  function hinge(j: number): void {
    const p = PARENT[j], k = j * 12; rot(p, HA[k], HA[k + 1], HA[k + 2], 9); rot(j, HA[k + 3], HA[k + 4], HA[k + 5], 12);
    const a = T[9], b = T[10], c = T[11], x = T[13] * c - T[14] * b, y = T[14] * a - T[12] * c, z = T[12] * b - T[13] * a, s = Math.sqrt(x * x + y * y + z * z), l = TIGHT * (s > STIFF ? STIFF / s : 1);
    // both axes along each other
    bound = true; K[0] = TIGHT * (1 - a * a); K[1] = -TIGHT * a * b; K[2] = -TIGHT * a * c; K[3] = TIGHT * (1 - b * b); K[4] = -TIGHT * b * c; K[5] = TIGHT * (1 - c * c); KE[0] = x * l; KE[1] = y * l; KE[2] = z * l;
    flexion(j); const f = T[12] < -2 ? T[12] + 2 * Math.PI : T[12], lo = FLEX[0] - OVER[j * 2] * give, hi = FLEX[1] + OVER[j * 2 + 1] * give; if (f > hi) hold(j, a, b, c, hi - f); else if (f < lo) hold(j, a, b, c, lo - f);
  }

  /* ---------- contact ---------- */
  const NEXT = new Int32Array(MOST), FELT = new Uint8Array(MOST), HEAD = new Int32Array(N), CB = new Int32Array(MOST), CO = new Uint8Array(MOST), CI = new Int32Array(MOST), CW = new Int32Array(MOST), CV = f64(MOST * 12),
    CS = f64(MOST * 4), DEEP = f64(MOST), STUCK = new Uint8Array(MOST), CT = f64(MOST * 6);
  let n = 0;
  /** Part b touches with the spot r from its middle something `deep` within, whose surface moves with s. The way out, friction and bounce follow when all contacts are known. */
  function meet(b: number, rx: number, ry: number, rz: number, nx: number, ny: number, nz: number, deep: number, sx: number, sy: number, sz: number, rub: number, bounce: number, on: number, ref: number, wheel: number): void {
    if (n >= MOST) return; const k = n * 12, o = b * 3, came = -((V0[o] + W0[o + 1] * rz - W0[o + 2] * ry - sx) * nx + (V0[o + 1] + W0[o + 2] * rx - W0[o] * rz - sy) * ny + (V0[o + 2] + W0[o] * ry - W0[o + 1] * rx - sz) * nz);
    deep = Math.min(deep, (Math.max(0, came) + (on === CAR ? OUT_CAR : OUT_REST)) * beat);
    // a spot that hardly moves along the surface sticks to it: it wants back to where it was before this substep. The sweep lets go of it when that takes more than friction can give
    STUCK[n] = 0;
    if (b < B && !wheel) {
      const i = b * 3, x = V0[i] + W0[i + 1] * rz - W0[i + 2] * ry - sx, y = V0[i + 1] + W0[i + 2] * rx - W0[i] * rz - sy, z = V0[i + 2] + W0[i] * ry - W0[i + 1] * rx - sz, u = x * nx + y * ny + z * nz, tx = x - u * nx,
        ty = y - u * ny, tz = z - u * nz;
      if (tx * tx + ty * ty + tz * tz < GRIP * GRIP) { const t = n * 6; STUCK[n] = 1; CT[t] = CT[t + 3] = -tx * beat; CT[t + 1] = CT[t + 4] = -ty * beat; CT[t + 2] = CT[t + 5] = -tz * beat; }
    }
    if (on !== GROUND && b < B) LEANS[b] = age; NEXT[n] = HEAD[b]; HEAD[b] = n; CB[n] = b; CO[n] = on; CI[n] = ref; CW[n] = wheel; CV[k] = CV[k + 9] = rx; CV[k + 1] = CV[k + 10] = ry; CV[k + 2] = CV[k + 11] = rz; CV[k + 3] = nx;
    CV[k + 4] = ny; CV[k + 5] = nz;
    CV[k + 6] = sx; CV[k + 7] = sy; CV[k + 8] = sz; CS[n * 4] = 0; CS[n * 4 + 1] = rub; CS[n * 4 + 2] = bounce; CS[n * 4 + 3] = DEEP[n] = deep; n++;
  }
  const HIGH = f64(KEEP * KEEP), KEY = new Int32Array(KEEP * KEEP).fill(0x7fffffff);
  const level = (i: number, j: number): number => { const k = (i & KEEP - 1) * KEEP + (j & KEEP - 1), key = (i & 0xffff) << 16 | j & 0xffff; if (KEY[k] !== key) { KEY[k] = key; HIGH[k] = place.height(i * MESH, j * MESH); } return HIGH[k]; };
  /** Height of the ground into T[20], its slopes along x and z into T[21], T[22]. Between two points of which one lies on a bridge and the other one in the valley there is an edge, no ramp. */
  function ground(x: number, z: number): void {
    const u = x / MESH, v = z / MESH, i = Math.floor(u), j = Math.floor(v), f = u - i, g = v - j, a = level(i, j), b = level(i + 1, j), c = level(i, j + 1), d = level(i + 1, j + 1), e = a + (b - a) * f, h = c + (d - c) * f;
    if (Math.max(a, b, c, d) - Math.min(a, b, c, d) > EDGE) { T[20] = place.height(x, z); T[21] = T[22] = 0; return; }
    T[20] = e + (h - e) * g; T[21] = ((b - a) * (1 - g) + (d - c) * g) / MESH; T[22] = (h - e) / MESH;
  }

  /** What stands around the body [0] and around the board [1], which may lie far from him. */
  const around = [0, 1].map(() => ({ things: [] as Solid[], fences: [0, 1].map((): Fence => ({ x: 0, y: 0, z: 0, tx: 0, tz: 1, nx: 1, nz: 0, bend: 0, rise: 0, from: -99, to: 99, h: 0, wide: 0, stuff: 'steel' })), n: 0 })),
    keepIn = [true, true], shown = [false, false], side = [0, 0], known = new Set<Solid>(), met: Solid[] = [];
  let rubs = 1, eased = 1, first = 0;
  /** The real shape of a parked car, a rock or a tree; whatever has none is a cylinder or a box. */
  const { nature } = shapes, formOf = (o: Solid): Shape | undefined => (o.car ? shapes[o.car.kind] : o.form && nature?.get(o.form.model)), plain = (o: Solid) => !o.car && !(nature && (o.form || o.covered));
  const away = (o: Solid, x: number, z: number): number => (nature && o.form ? Math.hypot(x - o.x, z - o.z) - o.form.reach : gap(o, x, z));
  function survey(o: (typeof around)[0], x: number, z: number, reach: number): void {
    place.look(x, z); o.n = Math.min(2, place.fences.length); for (let f = 0; f < o.n; f++) Object.assign(o.fences[f], place.fences[f]); o.things.length = 0;
    for (let k = 0; k < 4; k++) { const l = place.near(x + (k & 1 ? 0.5 : -0.5), z + (k & 2 ? 0.5 : -0.5)); for (let i = 0; i < l.length; i++) if (away(l[i], x, z) < reach && !o.things.includes(l[i])) o.things.push(l[i]); }
  }
  const car = { id: 0, kind: 'wagon', tint: 0, x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0, s: 0, d: 0, speed: 0, steer: 0, wheel: 0 } as CarView, list: number[] = [],
    C = { n: 0, id: new Int32Array(CARS), kind: [] as CarView['kind'][], a: f64(CARS * 12), b: f64(CARS * 12), m: f64(CARS * 12), v: f64(CARS * 12), hit: f64(CARS), hard: f64(CARS) };

  /** Fences and walls are thinner than an arm is long. Pushed out on the nearest way, an arm that has got halfway through would go to both sides at once and leap. So every part belongs where the joint is on which
   *  it hangs, counted from the pelvis outward: 1 or -1. 0: that joint is above the wall or beside its end, there the nearest way out is right.
   *  And a leg may lie in a narrow sign lengthwise, with a knee at one end and the foot at the other. So a part whose joint is in line with the sign comes out at the end only from which the limb came in,
   *  and something so narrow (REACHED: half as long as a leg) it leaves on its side only as long as it is within. */
  const WALLS = 16, THIN = 0.3, PAST = 0.5, REACHED = 0.5, VAGUE = 0.15, BELONGS = new Int8Array(WALLS * PARTS), ENDS = new Int8Array(WALLS * PARTS), CAME = new Int8Array(WALLS * PARTS);
  function belong(): void {
    const l = around[0].things; for (let t = 0; t < l.length && t < WALLS; t++) {
      const o = l[t], box = o.box, thin = box && plain(o) && Math.min(box.hx, box.hz) <= THIN; for (let b = 0; b < PARTS; b++) {
        if (!thin) { BELONGS[t * PARTS + b] = ENDS[t * PARTS + b] = CAME[t * PARTS + b] = 0; continue; } const h = hang[b], i = b * 3; if (b) rot(b, h[0], h[1], h[2], 0); else T[0] = T[1] = T[2] = 0;
        const x = X[i] + T[0] - o.x, z = X[i + 2] + T[2] - o.z, u = x * box.ux + z * box.uz, v = z * box.ux - x * box.uz, along = box.hx > box.hz;
        const far = along ? u : v, off = along ? v : u, half = along ? box.hx : box.hz, wide = along ? box.hz : box.hx, w = t * PARTS + b, up = t * PARTS + PARENT[b], past = Math.abs(far) > half; let own = off < 0 ? -1 : 1;
        // in line with the wall and past its end that joint says nothing, limbs pass on either side: there the middle of the part does, once it is beside the wall
        if (past && Math.abs(off) < wide + VAGUE) { const x = X[i] - o.x, z = X[i + 2] - o.z, u = x * box.ux + z * box.uz, v = z * box.ux - x * box.uz; own = Math.abs(along ? u : v) > half ? 0 : (along ? v : u) < 0 ? -1 : 1; }
        BELONGS[w] = X[i + 1] + T[1] > o.y + o.h || Math.abs(far) > half + PAST ? 0 : (b ? BELONGS[up] : 0) || own; CAME[w] = (b ? CAME[up] : 0) || (past ? Math.sign(far) : 0); ENDS[w] = Math.abs(off) < wide + 0.05 ? CAME[w] : 0;
      }
    }
  }
  function contacts(): void {
    if (!first) belong(); for (let b = first; b < parts; b++) {
      const i = b * 3, reach = REACH[b], from = FROM[b], to = FROM[b + 1], deck_ = b === B, bounce = deck_ ? 0.3 : 0.1, { things, fences, n: rails } = around[deck_ ? 1 : 0]; ground(X[i], X[i + 2]);
      if (X[i + 1] - T[20] < reach * (1 + Math.abs(T[21]) + Math.abs(T[22])) + 0.05) for (let k = from; k < to; k++) {
        rot(b, BL[k * 3], BL[k * 3 + 1], BL[k * 3 + 2], 0); const rx = T[0], ry = T[1], rz = T[2], y = X[i + 1] + ry, r = BR[k]; ground(X[i] + rx, X[i + 2] + rz);
        const l = 1 / Math.sqrt(1 + T[21] * T[21] + T[22] * T[22]), deep = r - (y - T[20]) * l - SUNK[k] * give; if (deep <= 0) continue;
        const nx = -T[21] * l, nz = -T[22] * l; meet(b, rx - nx * r, ry - l * r, rz - nz * r, nx, l, nz, deep, 0, 0, 0, deck_ ? 0.55 : rubs, bounce, GROUND, 0, BW[k]);
      }
      for (let f = 0; f < rails; f++) {
        const F = fences[f], keep = b < 3 && keepIn[side[f]], px = X[i] - F.x, pz = X[i + 2] - F.z, pa = px * F.tx + pz * F.tz, po = px * F.nx + pz * F.nz - F.bend / 2 * pa * pa;
        if (po > reach || (!keep && (po < -F.wide - reach || X[i + 1] - F.y - F.rise * pa > F.h + reach))) continue;
        if (pa < F.from - reach || pa > F.to + reach) continue;
        for (let k = from; k < to; k++) {
          rot(b, BL[k * 3], BL[k * 3 + 1], BL[k * 3 + 2], 0);
          const rx = T[0], ry = T[1], rz = T[2], r = BR[k], x = X[i] + rx - F.x, z = X[i + 2] + rz - F.z, a = x * F.tx + z * F.tz, o = x * F.nx + z * F.nz - F.bend / 2 * a * a, end = Math.max(F.from - a, a - F.to);
          if (o >= r || end >= r) continue;
          // how far outside of the block it is: across, above, beyond its end; and the shortest way out
          const up = X[i + 1] + ry - F.y - F.rise * a - F.h, h = Math.abs(o + F.wide / 2) - F.wide / 2, s = o > -F.wide / 2 ? 1 : -1, e = F.from - a > a - F.to ? -1 : 1; let d: number, nn = 0, nu = 0, nt = 0;
          if (keep && end < 0) { d = o; nn = 1; if (end > o) { d = end; nn = 0; nt = e; } } else if (h > 0 || up > 0 || end > 0) {
            const p = Math.max(h, 0), q = Math.max(up, 0), t = Math.max(end, 0); d = Math.sqrt(p * p + q * q + t * t); nn = s * p / d; nu = q / d; nt = e * t / d;
          } else if (h >= up && h >= end) { d = h; nn = s; } else if (up >= end) { d = up; nu = 1; } else { d = end; nt = e; }
          const deep = r - d; if (deep <= 0) continue; const nx = F.nx * nn + F.tx * nt, nz = F.nz * nn + F.tz * nt; meet(b, rx - nx * r, ry - nu * r, rz - nz * r, nx, nu, nz, deep, 0, 0, 0, F.stuff === 'steel' ? 0.35 : 0.6, bounce, FENCE, f, 0);
        }
      }
      for (let t = 0; t < things.length; t++) {
        const o = things[t]; if (X[i + 1] - o.y - o.h > reach || X[i + 1] + reach < o.y - ROOTS || !plain(o) || gap(o, X[i], X[i + 2]) > reach) continue; const box = o.box;
        const on = deck_ || t >= WALLS || !box ? 0 : BELONGS[t * PARTS + b], end = on ? ENDS[t * PARTS + b] : 0, along = !!box && box.hx > box.hz;
        for (let k = from; k < to; k++) {
          rot(b, BL[k * 3], BL[k * 3 + 1], BL[k * 3 + 2], 0); const rx = T[0], ry = T[1], rz = T[2], r = BR[k], x = X[i] + rx - o.x, z = X[i + 2] + rz - o.z, up = X[i + 1] + ry - o.y - o.h; if (up >= r) continue;
          let d: number, nx: number, nz: number, ny = 0;
          if (box) {
            const u = x * box.ux + z * box.uz, v = z * box.ux - x * box.uz; let nu = 0, nv = 0;
            if (on) {                                          // f: along the wall, c: through it
              const f = along ? u : v, c = along ? v : u, half = along ? box.hx : box.hz, ec = on * c - (along ? box.hz : box.hx), via = ec <= 0 ? end : 0; if (f * via < -half) continue;           // what looks out at the other end is free
              const s = via || (f < 0 ? -1 : 1), ef = s * f - half; let nf = 0, nc = 0;
              if (ef > 0 && ec > 0) { d = Math.sqrt(ef * ef + ec * ec); nf = s * ef / d; nc = on * ec / d; } else if (ef > ec && (via || ef > 0 || half > REACHED)) { d = ef; nf = s; } else { d = ec; nc = on; } nu = along ? nf : nc; nv = along ? nc : nf;
            } else {
              const su = u < 0 ? -1 : 1, sv = v < 0 ? -1 : 1, eu = su * u - box.hx, ev = sv * v - box.hz;
              if (eu > 0 && ev > 0) { d = Math.sqrt(eu * eu + ev * ev); nu = su * eu / d; nv = sv * ev / d; } else if (eu > ev) { d = eu; nu = su; } else { d = ev; nv = sv; }
            } nx = nu * box.ux - nv * box.uz;
            nz = nu * box.uz + nv * box.ux;
          }
          else { const l = Math.sqrt(x * x + z * z) || 1e-9; d = l - o.r; nx = x / l; nz = z / l; }
          if (d >= r) continue; if (o.light && !o.soft) { if (!known.has(o)) { known.add(o); met.push(o); } break; }
          if (up > d) { nx = nz = 0; ny = 1; d = up; } else if (up > 0) { const l = Math.sqrt(d * d + up * up); nx *= d / l; nz *= d / l; ny = up / l; d = l; }
          const deep = r - d; if (deep > 0) meet(b, rx - nx * r, ry - ny * r, rz - nz * r, nx, ny, nz, deep, 0, 0, 0, o.kind === 'tree' ? 0.7 : 0.6, o.soft ? 0 : bounce, THING, t, 0);
        }
      }
    }
    for (let c = 0; c < C.n; c++) steel(shapes[C.kind[c]], C.m, c * 12, c, first, parts);
    // parked ones, rocks and trees; the board may lie beside another one than he does
    if (!first) formed(around[0].things, mid[0], mid[2], 1.6, 0, B); if (deck) formed(around[1].things, X[B * 3], X[B * 3 + 2], 0.8, B, N);
  }
  /** Contacts of the parts p0 to p1 with everything that has a real shape. */
  function formed(l: readonly Solid[], x: number, z: number, reach: number, p0: number, p1: number): void {
    for (let t = 0; t < l.length; t++) { const o = l[t], s = formOf(o); if (s && away(o, x, z) < reach) steel(s, (o.car ?? o.form)!.frame, 0, -1 - t, p0, p1, o.car ? 1 : o.form!.k, o.car ? 0.3 : o.kind === 'tree' ? 0.7 : 0.6); }
  }
  /** Contacts of the parts p0 to p1 with a car in the frame M: all balls that are near it, and the middle of every rod that may be. `ref` is the number of a car on the road, or -1 minus the number of a
   *  thing for a parked one, a rock or a tree, which is `k` times as large as its model and on which he drags as `rub` says. */
  function steel(s: Shape, M: Float64Array, m: number, ref: number, p0: number, p1: number, k_ = 1, rub = 0.22): void {
    let close = false; for (let b = p0; b < p1; b++) {
      const i = b * 3, from = FROM[b], to = FROM[b + 1]; if (distanceTo(s, M, m, X[i], X[i + 1], X[i + 2], OUT, k_) > REACH[b] + CLOTH) { GAP.fill(9, from, to); continue; } if (b < B) close = true;
      for (let k = from; k < to; k++) {
        rot(b, BL[k * 3], BL[k * 3 + 1], BL[k * 3 + 2], 0); const rx = T[0], ry = T[1], rz = T[2], r = BR[k] + CLOTH, d = GAP[k] = distanceTo(s, M, m, X[i] + rx, X[i + 1] + ry, X[i + 2] + rz, OUT, k_); if (d < r) dent(b, rx, ry, rz, r, d, M, m, ref, rub);
      }
    }
    if (close) for (let n = 0; n < NR; n++) {
      const a = RA[n], b = RB[n], r = RR[n] + CLOTH; if (Math.min(GAP[a], GAP[b]) - RH[n] >= r || GAP[a] < 0 || GAP[b] < 0) continue; const p = RP[n], q = PB[b], i = p * 3, j = q * 3;
      rot(p, BL[a * 3], BL[a * 3 + 1], BL[a * 3 + 2], 0); rot(q, BL[b * 3], BL[b * 3 + 1], BL[b * 3 + 2], 3);
      const rx = (T[0] + T[3] + X[j] - X[i]) / 2, ry = (T[1] + T[4] + X[j + 1] - X[i + 1]) / 2, rz = (T[2] + T[5] + X[j + 2] - X[i + 2]) / 2, d = distanceTo(s, M, m, X[i] + rx, X[i + 1] + ry, X[i + 2] + rz, OUT, k_);
      if (d < r) dent(p, rx, ry, rz, r, d, M, m, ref, rub);
    }
  }
  /** A round spot of radius r at (rx, ry, rz) from the middle of part b is nearer than that to a car; the way out is in OUT. */
  function dent(b: number, rx: number, ry: number, rz: number, r: number, d: number, M: Float64Array, m: number, ref: number, rub: number): void {
    const i = b * 3, nx = OUT[0], ny = OUT[1], nz = OUT[2], ax = rx - nx * r, ay = ry - ny * r, az = rz - nz * r, bounce = b === B ? 0.3 : 0.12, v = C.v;
    if (ref < 0) { meet(b, ax, ay, az, nx, ny, nz, r - d, 0, 0, 0, rub, bounce, THING, -1 - ref, 0); return; }
    const x = X[i] + ax - M[m + 9], y = X[i + 1] + ay - M[m + 10], z = X[i + 2] + az - M[m + 11], u = x * M[m] + y * M[m + 1] + z * M[m + 2], h = x * M[m + 3] + y * M[m + 4] + z * M[m + 5], w = x * M[m + 6] + y * M[m + 7] + z * M[m + 8];
    meet(b, ax, ay, az, nx, ny, nz, r - d, v[m + 9] + u * v[m] + h * v[m + 3] + w * v[m + 6], v[m + 10] + u * v[m + 1] + h * v[m + 4] + w * v[m + 7], v[m + 11] + u * v[m + 2] + h * v[m + 5] + w * v[m + 8], rub, bounce, CAR, ref, 0);
  }

  /** Which rail is which, and whether it holds his trunk in however high he comes: that goes by the side on which his middle is, because the head of somebody who leans over a rail is beyond it at once.
   *  It is decided before he is beside the rail, or when the rail first shows up. */
  function rails(): void {
    const had = shown[0], had1 = shown[1]; shown[0] = shown[1] = false;
    for (let f = 0; f < around[0].n; f++) {
      const F = around[0].fences[f], k = side[f] = F.nx * -F.tz + F.nz * F.tx < 0 ? 1 : 0, x = mid[0] - F.x, z = mid[2] - F.z, a = x * F.tx + z * F.tz; shown[k] = true;
      if (!(k ? had1 : had) || a < F.from || a > F.to) keepIn[k] = x * F.nx + z * F.nz - F.bend / 2 * a * a > -F.wide / 2;
    }
  }

  /* ---------- the sweep ---------- */
  const HINGED = new Uint8Array(PARTS), SUM = f64(PARTS * 27), KEPT = f64(PARTS * 33), MOVE = f64(PARTS * 6), XC = f64(N * 3), QC = f64(N * 4); for (const j of HINGES) HINGED[j] = 1;
  /** The least movement (weighed by mass) that closes all joints, keeps their limits and takes every spot out of what it is in. How much a part minds being moved is a quadratic form: A for moving, D for
   *  turning, L between both, and g for what already pulls at it. From the outside in every part is written down as seen from its joint, its own turning is eliminated, and what is left goes to its
   *  parent; then, from the hips out, everybody moves accordingly. Returns the widest turn. */
  function sweep(): number {
    SUM.fill(0);
    for (let j = PARTS - 1; j >= 0; j--) {                     // children come after their parents, so they are done first
      const i = j * 3, v = j * 27, ux = U[i], uy = U[i + 1], uz = U[i + 2], mt = 1 / IT[j], ma = 1 / IA[j] - mt, m = 1 / IM[j]; let a0 = SUM[v] + m, a1 = SUM[v + 1], a2 = SUM[v + 2], a3 = SUM[v + 3] + m, a4 = SUM[v + 4], a5 = SUM[v + 5] + m;
      let l0 = SUM[v + 6], l1 = SUM[v + 7], l2 = SUM[v + 8], l3 = SUM[v + 9], l4 = SUM[v + 10], l5 = SUM[v + 11], l6 = SUM[v + 12], l7 = SUM[v + 13], l8 = SUM[v + 14], d0 = SUM[v + 15] + mt + ma * ux * ux,
        d1 = SUM[v + 16] + ma * ux * uy, d2 = SUM[v + 17] + ma * ux * uz, d3 = SUM[v + 18] + mt + ma * uy * uy, d4 = SUM[v + 19] + ma * uy * uz, d5 = SUM[v + 20] + mt + ma * uz * uz;
      let g0 = SUM[v + 21], g1 = SUM[v + 22], g2 = SUM[v + 23], g3 = SUM[v + 24], g4 = SUM[v + 25], g5 = SUM[v + 26];
      for (let c = HEAD[j]; c >= 0; c = NEXT[c]) {             // what it leans on, as a very stiff spring
        if (!FELT[c]) continue; const k = c * 12, rx = CV[k], ry = CV[k + 1], rz = CV[k + 2], a = CV[k + 3], b = CV[k + 4], d = CV[k + 5]; if (STUCK[c]) {
          const t = c * 6, w = CS[c * 4 + 3], x = FIRM * (a * w + CT[t]), y = FIRM * (b * w + CT[t + 1]), z = FIRM * (d * w + CT[t + 2]), fx = FIRM * rx, fy = FIRM * ry, fz = FIRM * rz; a0 += FIRM; a3 += FIRM; a5 += FIRM;
          l1 -= fz; l2 += fy; l3 += fz; l5 -= fx; l6 -= fy; l7 += fx; d0 += fy * ry + fz * rz; d1 -= fx * ry; d2 -= fx * rz; d3 += fx * rx + fz * rz; d4 -= fy * rz; d5 += fx * rx + fy * ry; g0 -= x; g1 -= y; g2 -= z;
          g3 -= ry * z - rz * y; g4 -= rz * x - rx * z; g5 -= rx * y - ry * x; continue;
        }
        const e = ry * d - rz * b, f = rz * a - rx * d, g = rx * b - ry * a, w = CS[c * 4 + 3] * FIRM, wa = FIRM * a, wb = FIRM * b, wd = FIRM * d, we = FIRM * e, wf = FIRM * f, wg = FIRM * g;
        a0 += wa * a; a1 += wa * b; a2 += wa * d; a3 += wb * b; a4 += wb * d; a5 += wd * d; l0 += we * a; l1 += we * b; l2 += we * d; l3 += wf * a; l4 += wf * b; l5 += wf * d; l6 += wg * a; l7 += wg * b; l8 += wg * d;
        d0 += we * e; d1 += we * f; d2 += we * g; d3 += wf * f; d4 += wf * g; d5 += wg * g; g0 -= w * a; g1 -= w * b; g2 -= w * d; g3 -= w * e; g4 -= w * f; g5 -= w * g;
      }
      if (!j) {                                                // the hips hang on nothing
        const t0 = d3 * d5 - d4 * d4, t1 = d2 * d4 - d1 * d5, t2 = d1 * d4 - d2 * d3, k = 1 / (d0 * t0 + d1 * t1 + d2 * t2), i0 = t0 * k, i1 = t1 * k, i2 = t2 * k, i3 = (d0 * d5 - d2 * d2) * k, i4 = (d1 * d2 - d0 * d4) * k,
          i5 = (d0 * d3 - d1 * d1) * k;
        const w0 = i0 * l0 + i1 * l3 + i2 * l6, w1 = i0 * l1 + i1 * l4 + i2 * l7, w2 = i0 * l2 + i1 * l5 + i2 * l8, w3 = i1 * l0 + i3 * l3 + i4 * l6, w4 = i1 * l1 + i3 * l4 + i4 * l7, w5 = i1 * l2 + i3 * l5 + i4 * l8,
          w6 = i2 * l0 + i4 * l3 + i5 * l6, w7 = i2 * l1 + i4 * l4 + i5 * l7, w8 = i2 * l2 + i4 * l5 + i5 * l8;
        a0 -= l0 * w0 + l3 * w3 + l6 * w6; a1 -= l0 * w1 + l3 * w4 + l6 * w7; a2 -= l0 * w2 + l3 * w5 + l6 * w8; a3 -= l1 * w1 + l4 * w4 + l7 * w7; a4 -= l1 * w2 + l4 * w5 + l7 * w8; a5 -= l2 * w2 + l5 * w5 + l8 * w8;
        const h0 = w0 * g3 + w3 * g4 + w6 * g5 - g0, h1 = w1 * g3 + w4 * g4 + w7 * g5 - g1, h2 = w2 * g3 + w5 * g4 + w8 * g5 - g2, s0 = a3 * a5 - a4 * a4, s1 = a2 * a4 - a1 * a5, s2 = a1 * a4 - a2 * a3, o = 1 / (a0 * s0 + a1 * s1 + a2 * s2);
        const x = (s0 * h0 + s1 * h1 + s2 * h2) * o, y = (s1 * h0 + (a0 * a5 - a2 * a2) * h1 + (a1 * a2 - a0 * a4) * h2) * o, z = (s2 * h0 + (a1 * a2 - a0 * a4) * h1 + (a0 * a3 - a1 * a1) * h2) * o; MOVE[0] = x; MOVE[1] = y;
        MOVE[2] = z; MOVE[3] = -i0 * g3 - i1 * g4 - i2 * g5 - w0 * x - w1 * y - w2 * z; MOVE[4] = -i1 * g3 - i3 * g4 - i4 * g5 - w3 * x - w4 * y - w5 * z; MOVE[5] = -i2 * g3 - i4 * g4 - i5 * g5 - w6 * x - w7 * y - w8 * z; break;
      }
      const p = PARENT[j], q = p * 3, o = p * 27, n = j * 33; rot(p, LA[i], LA[i + 1], LA[i + 2], 0); rot(j, LB[i], LB[i + 1], LB[i + 2], 3);
      const rx = T[0], ry = T[1], rz = T[2], sx = T[3], sy = T[4], sz = T[5], cx = X[q] + rx - X[i] - sx, cy = X[q + 1] + ry - X[i + 1] - sy, cz = X[q + 2] + rz - X[i + 2] - sz;
      bound = false; K[0] = K[1] = K[2] = K[3] = K[4] = K[5] = KE[0] = KE[1] = KE[2] = 0; if (HINGED[j]) hinge(j); else socket(j);
      if (NUMB[j] > 0) {
        const q = PARENT[j] * 3, k = 8 * NUMB[j] * NUMB[j], h = k * beat; bound = true; K[0] += k; K[3] += k; K[5] += k; if (!again) { KE[0] -= h * (W0[i] - W0[q]); KE[1] -= h * (W0[i + 1] - W0[q + 1]); KE[2] -= h * (W0[i + 2] - W0[q + 2]); }
      }
      // seen from the joint: x = d + s x turn
      const e0 = l1 * sz - l2 * sy, e1 = l2 * sx - l0 * sz, e2 = l0 * sy - l1 * sx, e3 = l4 * sz - l5 * sy, e4 = l5 * sx - l3 * sz, e5 = l3 * sy - l4 * sx, e6 = l7 * sz - l8 * sy, e7 = l8 * sx - l6 * sz, e8 = l6 * sy - l7 * sx;
      l0 += sz * a1 - sy * a2; l1 += sz * a3 - sy * a4; l2 += sz * a4 - sy * a5; l3 += sx * a2 - sz * a0; l4 += sx * a4 - sz * a1; l5 += sx * a5 - sz * a2; l6 += sy * a0 - sx * a1; l7 += sy * a1 - sx * a3; l8 += sy * a2 - sx * a4;
      d0 += l1 * sz - l2 * sy + e0 + K[0]; d1 += l2 * sx - l0 * sz + e3 + K[1]; d2 += l0 * sy - l1 * sx + e6 + K[2]; d3 += l5 * sx - l3 * sz + e4 + K[3]; d4 += l3 * sy - l4 * sx + e7 + K[4]; d5 += l6 * sy - l7 * sx + e8 + K[5];
      g3 += sz * g1 - sy * g2 - KE[0]; g4 += sx * g2 - sz * g0 - KE[1]; g5 += sy * g0 - sx * g1 - KE[2];
      const t0 = d3 * d5 - d4 * d4, t1 = d2 * d4 - d1 * d5, t2 = d1 * d4 - d2 * d3, k = 1 / (d0 * t0 + d1 * t1 + d2 * t2), i0 = t0 * k, i1 = t1 * k, i2 = t2 * k, i3 = (d0 * d5 - d2 * d2) * k, i4 = (d1 * d2 - d0 * d4) * k,
        i5 = (d0 * d3 - d1 * d1) * k;
      const w0 = i0 * l0 + i1 * l3 + i2 * l6, w1 = i0 * l1 + i1 * l4 + i2 * l7, w2 = i0 * l2 + i1 * l5 + i2 * l8, w3 = i1 * l0 + i3 * l3 + i4 * l6, w4 = i1 * l1 + i3 * l4 + i4 * l7, w5 = i1 * l2 + i3 * l5 + i4 * l8,
        w6 = i2 * l0 + i4 * l3 + i5 * l6, w7 = i2 * l1 + i4 * l4 + i5 * l7, w8 = i2 * l2 + i4 * l5 + i5 * l8, y0 = i0 * g3 + i1 * g4 + i2 * g5, y1 = i1 * g3 + i3 * g4 + i4 * g5, y2 = i2 * g3 + i4 * g4 + i5 * g5;
      a0 -= l0 * w0 + l3 * w3 + l6 * w6; a1 -= l0 * w1 + l3 * w4 + l6 * w7; a2 -= l0 * w2 + l3 * w5 + l6 * w8; a3 -= l1 * w1 + l4 * w4 + l7 * w7; a4 -= l1 * w2 + l4 * w5 + l7 * w8; a5 -= l2 * w2 + l5 * w5 + l8 * w8;
      const fx = a0 * cx + a1 * cy + a2 * cz + g0 - l0 * y0 - l3 * y1 - l6 * y2, fy = a1 * cx + a3 * cy + a4 * cz + g1 - l1 * y0 - l4 * y1 - l7 * y2, fz = a2 * cx + a4 * cy + a5 * cz + g2 - l2 * y0 - l5 * y1 - l8 * y2;
      // and handed on: d = gap + move of the parent + its turn x r
      const m0 = ry * a2 - rz * a1, m1 = ry * a4 - rz * a3, m2 = ry * a5 - rz * a4, m3 = rz * a0 - rx * a2, m4 = rz * a1 - rx * a4, m5 = rz * a2 - rx * a5, m6 = rx * a1 - ry * a0, m7 = rx * a3 - ry * a1, m8 = rx * a4 - ry * a2;
      SUM[o] += a0; SUM[o + 1] += a1; SUM[o + 2] += a2; SUM[o + 3] += a3; SUM[o + 4] += a4; SUM[o + 5] += a5; SUM[o + 6] += m0; SUM[o + 7] += m1; SUM[o + 8] += m2; SUM[o + 9] += m3; SUM[o + 10] += m4; SUM[o + 11] += m5;
      SUM[o + 12] += m6; SUM[o + 13] += m7; SUM[o + 14] += m8;
      SUM[o + 15] += m2 * ry - m1 * rz; SUM[o + 16] += m5 * ry - m4 * rz; SUM[o + 17] += m8 * ry - m7 * rz; SUM[o + 18] += m3 * rz - m5 * rx; SUM[o + 19] += m6 * rz - m8 * rx; SUM[o + 20] += m7 * rx - m6 * ry; SUM[o + 21] += fx;
      SUM[o + 22] += fy; SUM[o + 23] += fz; SUM[o + 24] += ry * fz - rz * fy; SUM[o + 25] += rz * fx - rx * fz; SUM[o + 26] += rx * fy - ry * fx;
      if (bound) {                                             // a limit also turns the parent
        const k0 = K[0], k1 = K[1], k2 = K[2], k3 = K[3], k4 = K[4], k5 = K[5], n0 = k0 * w0 + k1 * w3 + k2 * w6, n1 = k0 * w1 + k1 * w4 + k2 * w7, n2 = k0 * w2 + k1 * w5 + k2 * w8, n3 = k1 * w0 + k3 * w3 + k4 * w6,
          n4 = k1 * w1 + k3 * w4 + k4 * w7, n5 = k1 * w2 + k3 * w5 + k4 * w8, n6 = k2 * w0 + k4 * w3 + k5 * w6, n7 = k2 * w1 + k4 * w4 + k5 * w7, n8 = k2 * w2 + k4 * w5 + k5 * w8;
        const b0 = k0 * i0 + k1 * i1 + k2 * i2, b1 = k0 * i1 + k1 * i3 + k2 * i4, b2 = k0 * i2 + k1 * i4 + k2 * i5, b3 = k1 * i0 + k3 * i1 + k4 * i2, b4 = k1 * i1 + k3 * i3 + k4 * i4, b5 = k1 * i2 + k3 * i4 + k4 * i5,
          b6 = k2 * i0 + k4 * i1 + k5 * i2, b7 = k2 * i1 + k4 * i3 + k5 * i4, b8 = k2 * i2 + k4 * i4 + k5 * i5;
        const h0 = n1 * rz - n2 * ry, h1 = n2 * rx - n0 * rz, h2 = n0 * ry - n1 * rx, h3 = n4 * rz - n5 * ry, h4 = n5 * rx - n3 * rz, h5 = n3 * ry - n4 * rx, h6 = n7 * rz - n8 * ry, h7 = n8 * rx - n6 * rz, h8 = n6 * ry - n7 * rx;
        SUM[o + 6] += n0; SUM[o + 7] += n1; SUM[o + 8] += n2; SUM[o + 9] += n3; SUM[o + 10] += n4; SUM[o + 11] += n5; SUM[o + 12] += n6; SUM[o + 13] += n7; SUM[o + 14] += n8;
        SUM[o + 15] += k0 - b0 * k0 - b1 * k1 - b2 * k2 - 2 * h0; SUM[o + 16] += k1 - b0 * k1 - b1 * k3 - b2 * k4 - h1 - h3; SUM[o + 17] += k2 - b0 * k2 - b1 * k4 - b2 * k5 - h2 - h6;
        SUM[o + 18] += k3 - b3 * k1 - b4 * k3 - b5 * k4 - 2 * h4; SUM[o + 19] += k4 - b3 * k2 - b4 * k4 - b5 * k5 - h5 - h7; SUM[o + 20] += k5 - b6 * k2 - b7 * k4 - b8 * k5 - 2 * h8;
        SUM[o + 24] += n0 * cx + n1 * cy + n2 * cz + KE[0] + k0 * y0 + k1 * y1 + k2 * y2; SUM[o + 25] += n3 * cx + n4 * cy + n5 * cz + KE[1] + k1 * y0 + k3 * y1 + k4 * y2;
        SUM[o + 26] += n6 * cx + n7 * cy + n8 * cz + KE[2] + k2 * y0 + k4 * y1 + k5 * y2;
        KEPT[n + 21] = b0; KEPT[n + 22] = b3; KEPT[n + 23] = b6; KEPT[n + 24] = b1; KEPT[n + 25] = b4; KEPT[n + 26] = b7; KEPT[n + 27] = b2; KEPT[n + 28] = b5; KEPT[n + 29] = b8;
      } else for (let c = 21; c < 30; c++) KEPT[n + c] = 0;
      KEPT[n] = rx; KEPT[n + 1] = ry; KEPT[n + 2] = rz; KEPT[n + 3] = sx; KEPT[n + 4] = sy; KEPT[n + 5] = sz; KEPT[n + 6] = cx; KEPT[n + 7] = cy; KEPT[n + 8] = cz; KEPT[n + 9] = y0; KEPT[n + 10] = y1; KEPT[n + 11] = y2;
      KEPT[n + 12] = w0; KEPT[n + 13] = w1; KEPT[n + 14] = w2; KEPT[n + 15] = w3; KEPT[n + 16] = w4; KEPT[n + 17] = w5; KEPT[n + 18] = w6; KEPT[n + 19] = w7; KEPT[n + 20] = w8;
    }
    let wide = MOVE[3] * MOVE[3] + MOVE[4] * MOVE[4] + MOVE[5] * MOVE[5];
    for (let j = 1; j < PARTS; j++) {
      const n = j * 33, o = j * 6, p = PARENT[j] * 6, a = MOVE[p + 3], b = MOVE[p + 4], c = MOVE[p + 5], dx = KEPT[n + 6] + MOVE[p] + b * KEPT[n + 2] - c * KEPT[n + 1],
        dy = KEPT[n + 7] + MOVE[p + 1] + c * KEPT[n] - a * KEPT[n + 2], dz = KEPT[n + 8] + MOVE[p + 2] + a * KEPT[n + 1] - b * KEPT[n], sx = KEPT[n + 3], sy = KEPT[n + 4], sz = KEPT[n + 5];
      const u = KEPT[n + 21] * a + KEPT[n + 22] * b + KEPT[n + 23] * c - KEPT[n + 9] - KEPT[n + 12] * dx - KEPT[n + 13] * dy - KEPT[n + 14] * dz,
        v = KEPT[n + 24] * a + KEPT[n + 25] * b + KEPT[n + 26] * c - KEPT[n + 10] - KEPT[n + 15] * dx - KEPT[n + 16] * dy - KEPT[n + 17] * dz,
        w = KEPT[n + 27] * a + KEPT[n + 28] * b + KEPT[n + 29] * c - KEPT[n + 11] - KEPT[n + 18] * dx - KEPT[n + 19] * dy - KEPT[n + 20] * dz;
      MOVE[o] = dx + sy * w - sz * v; MOVE[o + 1] = dy + sz * u - sx * w; MOVE[o + 2] = dz + sx * v - sy * u; MOVE[o + 3] = u; MOVE[o + 4] = v; MOVE[o + 5] = w; wide = Math.max(wide, u * u + v * v + w * w);
    } return Math.sqrt(wide);
  }
  /** How hard spot c presses if everybody moves as the sweep says; below zero it would be glued on. */
  function presses(c: number): number {
    const o = CB[c] * 6, q = c * 12, rx = CV[q], ry = CV[q + 1], rz = CV[q + 2];
    return FIRM * (CS[c * 4 + 3] - CV[q + 3] * (MOVE[o] + MOVE[o + 4] * rz - MOVE[o + 5] * ry) - CV[q + 4] * (MOVE[o + 1] + MOVE[o + 5] * rx - MOVE[o + 3] * rz) - CV[q + 5] * (MOVE[o + 2] + MOVE[o + 3] * ry - MOVE[o + 4] * rx));
  }
  /** Whether a spot that sticks would need more than friction has. */
  function slips(c: number, press: number): boolean {
    const o = CB[c] * 6, q = c * 12, t = c * 6, rx = CV[q], ry = CV[q + 1], rz = CV[q + 2], nx = CV[q + 3], ny = CV[q + 4], nz = CV[q + 5], x = CT[t] - (MOVE[o] + MOVE[o + 4] * rz - MOVE[o + 5] * ry),
      y = CT[t + 1] - (MOVE[o + 1] + MOVE[o + 5] * rx - MOVE[o + 3] * rz), z = CT[t + 2] - (MOVE[o + 2] + MOVE[o + 3] * ry - MOVE[o + 4] * rx), u = x * nx + y * ny + z * nz, a = x - u * nx, b = y - u * ny, d = z - u * nz,
      most = CS[c * 4 + 1] * Math.max(0, press) / FIRM;
    return a * a + b * b + d * d > most * most;
  }
  /** Sweeps until nothing is left to do: spots that would be glued on are let go, and what turned far, for which one step is only roughly right, is done again. */
  function settle(): void {
    for (let r = 0; r < 5; r++) {
      again = r > 0; for (let c = 0; c < n; c++) FELT[c] = CS[c * 4 + 3] > -1e-5 ? 1 : 0; let wide = 0;
      for (let t = 0; t < 4; t++) {
        wide = sweep(); let off = false;
        for (let c = 0; c < n; c++) if (FELT[c] && CB[c] < B) { const f = CS[c * 4] + presses(c); if (f < -1e-3) { FELT[c] = 0; off = true; } else if (STUCK[c] && slips(c, f)) { STUCK[c] = 0; off = true; } } if (!off) break;
      }
      const part = wide > 0.35 ? 0.35 / wide : 1; for (let c = 0; c < n; c++) if (FELT[c] && CB[c] < B) CS[c * 4] += part * presses(c);
      for (let j = 0; j < PARTS; j++) {
        const i = j * 3, k = j * 4, o = j * 6, a = MOVE[o + 3] * part / 2, b = MOVE[o + 4] * part / 2, c = MOVE[o + 5] * part / 2, x = Q[k], y = Q[k + 1], z = Q[k + 2], w = Q[k + 3]; X[i] += MOVE[o] * part;
        X[i + 1] += MOVE[o + 1] * part; X[i + 2] += MOVE[o + 2] * part; Q[k] = x + a * w + b * z - c * y; Q[k + 1] = y - a * z + b * w + c * x; Q[k + 2] = z + a * y - b * x + c * w; Q[k + 3] = w - a * x - b * y - c * z; tidy(j);
      }
      if (wide < 0.06) return; carry(false);
    }
  }
  /** Where the spots that touch are now, and how deep. With `out` whatever is still inside goes straight out: what the sweep left over, and the board, which has no joints. */
  function carry(out: boolean): void {
    for (let c = 0; c < n; c++) {
      const b = CB[c], i = b * 3, k = c * 12, nx = CV[k + 3], ny = CV[k + 4], nz = CV[k + 5], j = b * 4, a = QC[j], e = QC[j + 1], f = QC[j + 2], g = QC[j + 3], x = CV[k + 9], y = CV[k + 10], z = CV[k + 11],
        tx = 2 * (f * y - e * z), ty = 2 * (a * z - f * x), tz = 2 * (e * x - a * y);
      rot(b, x + g * tx + f * ty - e * tz, y + g * ty + a * tz - f * tx, z + g * tz + e * tx - a * ty, 0);
      const rx = CV[k] = T[0], ry = CV[k + 1] = T[1], rz = CV[k + 2] = T[2], deep = CS[c * 4 + 3] = DEEP[c] - nx * (X[i] - XC[i] + rx - x) - ny * (X[i + 1] - XC[i + 1] + ry - y) - nz * (X[i + 2] - XC[i + 2] + rz - z);
      if (STUCK[c]) {
        const t = c * 6, dx = X[i] - XC[i] + rx - x, dy = X[i + 1] - XC[i + 1] + ry - y, dz = X[i + 2] - XC[i + 2] + rz - z, u = dx * nx + dy * ny + dz * nz; CT[t] = CT[t + 3] - dx + u * nx; CT[t + 1] = CT[t + 4] - dy + u * ny;
        CT[t + 2] = CT[t + 5] - dz + u * nz;
      }
      if (!out || deep <= 0) continue; const l = deep / gives(b, nx, ny, nz, rx, ry, rz); push(b, nx * l, ny * l, nz * l, rx, ry, rz); CS[c * 4] += l;
    }
  }

  /** The limbs as they lie now. */
  function segments(): void {
    for (let l = 0; l < NL; l++) {
      const p = LP[l], q = p * 3, i = L0[l] * 3, j = L1[l] * 3, o = l * 6; rot(p, BL[i], BL[i + 1], BL[i + 2], 0); rot(p, BL[j], BL[j + 1], BL[j + 2], 3); SEG[o] = X[q] + T[0]; SEG[o + 1] = X[q + 1] + T[1];
      SEG[o + 2] = X[q + 2] + T[2]; SEG[o + 3] = X[q] + T[3]; SEG[o + 4] = X[q + 1] + T[4]; SEG[o + 5] = X[q + 2] + T[5];
    }
  }
  /** Nearest points of two limbs: vector from the second to the first into T[0..2], its length into T[3], where along each into T[4], T[5]. */
  function closest(e: number, f: number): void {
    const a = e * 6, c = f * 6, ux = SEG[a + 3] - SEG[a], uy = SEG[a + 4] - SEG[a + 1], uz = SEG[a + 5] - SEG[a + 2], vx = SEG[c + 3] - SEG[c], vy = SEG[c + 4] - SEG[c + 1], vz = SEG[c + 5] - SEG[c + 2], wx = SEG[a] - SEG[c],
      wy = SEG[a + 1] - SEG[c + 1], wz = SEG[a + 2] - SEG[c + 2];
    const uu = ux * ux + uy * uy + uz * uz + 1e-9, vv = vx * vx + vy * vy + vz * vz + 1e-9, uv = ux * vx + uy * vy + uz * vz, uw = ux * wx + uy * wy + uz * wz, vw = vx * wx + vy * wy + vz * wz;
    let s = clamp01((uv * vw - uw * vv + 0.005 * uu * vv) / (uu * vv - uv * uv + 0.01 * uu * vv)); const t = clamp01((uv * s + vw) / vv); s = clamp01((uv * t - uw) / uu);
    const x = wx + ux * s - vx * t, y = wy + uy * s - vy * t, z = wz + uz * s - vz * t; T[0] = x; T[1] = y; T[2] = z; T[3] = Math.sqrt(x * x + y * y + z * z); T[4] = s; T[5] = t;
  }
  /** For each part the way out of what held it in the last substep, a unit vector, or nothing. */
  const HELD = f64(N * 3);
  function held(): void {
    HELD.fill(0); for (let c = 0; c < n; c++) { const i = CB[c] * 3, k = c * 12; for (let a = 0; a < 3; a++) HELD[i + a] += CV[k + 3 + a] * (0.01 + Math.max(0, CS[c * 4])); }
    for (let i = 0; i < N * 3; i += 3) { const l = Math.sqrt(HELD[i] * HELD[i] + HELD[i + 1] * HELD[i + 1] + HELD[i + 2] * HELD[i + 2]) || 1; HELD[i] /= l; HELD[i + 1] /= l; HELD[i + 2] /= l; }
  }
  const thick = (l: number, t: number) => BR[L0[l]] + (BR[L1[l]] - BR[L0[l]]) * t;
  /** On which side of the second limb of a pair the first one came near, as the second one sees it, and whether it is near. */
  const SIDE = f64(NP * 3), BY = new Uint8Array(NP);
  /** Parts that were pushed aside in this substep. */
  const SHIFTED = new Uint8Array(N);
  /** Limbs keep out of the trunk and of each other, each on the side on which it came near: a quick arm is through the middle of the chest from one look to the next, and the shortest way out would be at his
   *  back. The sweep knows nothing of this, so somebody who lies on his own arm would be pressed into it and pushed out again for ever: the more tired he is and the more his joints hold him, the less
   *  this does. */
  function apart(): void {
    if (!live) return; segments(); const firm = 1 - 0.65 * Math.max(tired, limp); for (let k = 0; k < live; k++) {
      const m = LIVE[k], e = PE[m], f = PF[m], q = m * 3; closest(e, f); let d = T[3]; const s = T[4], t = T[5], p = LP[e], o = LP[f], wide = thick(e, s) + thick(f, t); if (d > wide + 0.06) { BY[m] = 0; continue; }
      let nx = T[0], ny = T[1], nz = T[2], l0 = 1 / (d || 1); if (BY[m]) { rot(o, SIDE[q], SIDE[q + 1], SIDE[q + 2], 0); if (d < 1e-6) { nx = T[0]; ny = T[1]; nz = T[2]; l0 = 1; } else if (nx * T[0] + ny * T[1] + nz * T[2] < 0) { l0 = -l0; d = -d; } }
      nx *= l0; ny *= l0; nz *= l0; unrot(o, nx, ny, nz, 0); SIDE[q] = T[0]; SIDE[q + 1] = T[1]; SIDE[q + 2] = T[2]; BY[m] = 1;
      const deep = wide - d - SLACK[m] * give, soft = 1 - Math.min(1, NUMB[p || 1], NUMB[o || 1]); if (deep <= 0 || soft < 0.02) continue; const a = e * 6, c = f * 6; if (s > 0.35) LEANS[p] = age; if (t > 0.35) LEANS[o] = age;
      const rx = SEG[a] + (SEG[a + 3] - SEG[a]) * s - X[p * 3], ry = SEG[a + 1] + (SEG[a + 4] - SEG[a + 1]) * s - X[p * 3 + 1], rz = SEG[a + 2] + (SEG[a + 5] - SEG[a + 2]) * s - X[p * 3 + 2],
        qx = SEG[c] + (SEG[c + 3] - SEG[c]) * t - X[o * 3], qy = SEG[c + 1] + (SEG[c + 4] - SEG[c + 1]) * t - X[o * 3 + 1], qz = SEG[c + 2] + (SEG[c + 5] - SEG[c + 2]) * t - X[o * 3 + 2];
      const i = p * 3, j = o * 3, came = -((V0[i] + W0[i + 1] * rz - W0[i + 2] * ry - V0[j] - W0[j + 1] * qz + W0[j + 2] * qy) * nx + (V0[i + 1] + W0[i + 2] * rx - W0[i] * rz - V0[j + 1] - W0[j + 2] * qx + W0[j] * qz) * ny
        + (V0[i + 2] + W0[i] * ry - W0[i + 1] * rx - V0[j + 2] - W0[j] * qy + W0[j + 1] * qx) * nz);
      const u = 1 - 0.98 * smooth(0.05, 0.6, -HELD[i] * nx - HELD[i + 1] * ny - HELD[i + 2] * nz), w = 1 - 0.98 * smooth(0.05, 0.6, HELD[j] * nx + HELD[j + 1] * ny + HELD[j + 2] * nz);             // what lies on something hard does not give
      const l = Math.min(deep * firm, (Math.max(0, came) + 1) * beat) * soft / (gives(p, nx, ny, nz, rx, ry, rz) * u + gives(o, nx, ny, nz, qx, qy, qz) * w), lu = l * u, lw = -l * w; push(p, nx * lu, ny * lu, nz * lu, rx, ry, rz);
      push(o, nx * lw, ny * lw, nz * lw, qx, qy, qz); SHIFTED[p] = SHIFTED[o] = 1;
    }
  }

  /** The board gets out of his way, also from under him. It is light: he hardly feels it, and it shoots off to the side. */
  function clear(): void {
    if (!deck || age < 0.3) return; const o = NL * 6, i = B * 3; rot(B, 0, 0, deck.half[2] - 0.07, 0); for (let c = 0; c < 3; c++) { SEG[o + c] = X[i + c] + T[c]; SEG[o + 3 + c] = X[i + c] - T[c]; }
    for (let l = 0; l < NL; l++) {
      closest(l, NL); const d = T[3], r = thick(l, T[4]) + 0.075; if (d >= r) continue; const p = LP[l] * 3; let x = -T[0], y = -T[1] * 0.35, z = -T[2], n = Math.sqrt(x * x + z * z);
      if (n < 0.03) { x = X[i] - mid[0]; z = X[i + 2] - mid[2]; n = Math.sqrt(x * x + z * z); if (n < 0.05) { rot(B, 0, 0, 1, 0); x = T[0]; z = T[2]; } y = 0; } n = 1 / (Math.sqrt(x * x + y * y + z * z) || 1); x *= n; y *= n; z *= n;
      const want = Math.min(3, 0.4 + (r - d) / 0.05), has = (V[i] - V[p]) * x + (V[i + 1] - V[p + 1]) * y + (V[i + 2] - V[p + 2]) * z; if (has < want) { V[i] += x * (want - has); V[i + 1] += y * (want - has); V[i + 2] += z * (want - has); quiet = 0; gone = false; }
    }
  }

  /* ---------- what is reported ---------- */
  const pool: Touch[] = Array.from({ length: 24 }, () => ({ part: 0, on: 'ground', hard: 0, slip: 0, x: 0, y: 0, z: 0, nx: 0, ny: 1, nz: 0, thing: null, fence: null, car: -1 })), touches: Touch[] = [], LAST = f64(N * 4),
    scrape: Scrape[] = [0, 1].map(() => ({ on: 'ground', slip: 0, press: 0, x: 0, y: 0, z: 0 }));
  function tell(b: number, on: number, ref: number, hard: number, slip: number, k: number): void {
    const free = age - LAST[b * 4 + on]; LAST[b * 4 + on] = age; if (free < 0.12 || hard < 0.9) return; let o = touches.find(t => t.part === b && t.on === ONS[on]);
    if (!o) { if (touches.length >= pool.length) return; o = pool[touches.length]; touches.push(o); o.hard = 0; } if (hard < o.hard) return; const i = b * 3;
    o.part = b; o.on = ONS[on]; o.hard = hard; o.slip = slip; o.x = X[i] + CV[k]; o.y = X[i + 1] + CV[k + 1]; o.z = X[i + 2] + CV[k + 2]; o.nx = CV[k + 3]; o.ny = CV[k + 4]; o.nz = CV[k + 5];
    o.thing = on === THING ? around[b === B ? 1 : 0].things[ref] : null; o.fence = on === FENCE ? around[b === B ? 1 : 0].fences[ref].stuff : null; o.car = on === CAR ? C.id[ref] : -1;
  }

  /** Friction and bounce, from the speeds before and after. */
  function speeds(h: number): void {
    for (let c = 0; c < n; c++) {
      const b = CB[c], i = b * 3, k = c * 12, rx = CV[k], ry = CV[k + 1], rz = CV[k + 2], nx = CV[k + 3], ny = CV[k + 4], nz = CV[k + 5], sx = CV[k + 6], sy = CV[k + 7], sz = CV[k + 8], l = Math.max(0, CS[c * 4]), on = CO[c];
      const before = (V0[i] + W0[i + 1] * rz - W0[i + 2] * ry - sx) * nx + (V0[i + 1] + W0[i + 2] * rx - W0[i] * rz - sy) * ny + (V0[i + 2] + W0[i] * ry - W0[i + 1] * rx - sz) * nz,
        vx = V[i] + W[i + 1] * rz - W[i + 2] * ry - sx, vy = V[i + 1] + W[i + 2] * rx - W[i] * rz - sy, vz = V[i + 2] + W[i] * ry - W[i + 1] * rx - sz, out = vx * nx + vy * ny + vz * nz;
      // getting out of something is no speed: only what bounces back stays
      const want = before < -0.7 ? -before * CS[c * 4 + 2] : 0, j = (out > want ? -Math.min(out - want, DEEP[c] / h) : want - out) / gives(b, nx, ny, nz, rx, ry, rz); kick(b, nx * j, ny * j, nz * j, rx, ry, rz);
      const tx = vx - nx * out, ty = vy - ny * out, tz = vz - nz * out, slip = Math.sqrt(tx * tx + ty * ty + tz * tz), press = l / h; tell(b, on, CI[c], -before, slip, k);
      if (on === CAR && b < B) { C.hit[CI[c]] += press; if (-before > C.hard[CI[c]]) C.hard[CI[c]] = -before; }
      // soft flesh does not roll for long
      if (b < B && on !== CAR) { const w = Math.sqrt(W[i] * W[i] + W[i + 1] * W[i + 1] + W[i + 2] * W[i + 2]), t = Math.min(0.05 * press, 0.5 * w / IA[b]); if (w > 1e-6) spin(b, -W[i] / w * t, -W[i + 1] / w * t, -W[i + 2] / w * t); }
      if (slip < 1e-6 || STUCK[c]) continue; const rub = CS[c * 4 + 1], s = scrape[b === B ? 1 : 0]; if (slip * press > s.slip * s.press) { s.on = ONS[on]; s.slip = slip; s.press = press; s.x = X[i] + rx; s.y = X[i + 1] + ry; s.z = X[i + 2] + rz; }
      if (CW[c]) {                                             // a wheel rolls along its board or its shoe and scrapes across it
        rot(b, 0, 0, 1, 0); let fx = T[0], fy = T[1], fz = T[2]; const a = fx * nx + fy * ny + fz * nz; fx -= nx * a; fy -= ny * a; fz -= nz * a; const q = Math.sqrt(fx * fx + fy * fy + fz * fz); if (q > 0.5) {
          fx /= q; fy /= q; fz /= q;
          const gx = ny * fz - nz * fy, gy = nz * fx - nx * fz, gz = nx * fy - ny * fx, va = tx * fx + ty * fy + tz * fz, vc = tx * gx + ty * gy + tz * gz,
            ja = clamp(-va / gives(b, fx, fy, fz, rx, ry, rz), -0.03 * press, 0.03 * press), side = 0.8 * press * (b < B ? eased : 1), jc = clamp(-vc / gives(b, gx, gy, gz, rx, ry, rz), -side, side);
          kick(b, fx * ja + gx * jc, fy * ja + gy * jc, fz * ja + gz * jc, rx, ry, rz); continue; }
      }
      // it drags a limb along, but skin and shoes hardly turn a bone about itself: that would wind up a foot within a blink
      const ux = tx / slip, uy = ty / slip, uz = tz / slip, whole = IA[b]; if (b < B) IA[b] = whole * 0.12; const g = Math.min(rub * press, slip / gives(b, ux, uy, uz, rx, ry, rz)); kick(b, -ux * g, -uy * g, -uz * g, rx, ry, rz); IA[b] = whole;
    }
  }

  /* ---------- muscles ---------- */
  let age = 0, vigour = 0, calm = 0, asleep = false, seed = 0, limp = 0, quiet = 0, gone = false, tired = 0, beat = 1;
  /** Weak springs toward a pose that protects: chin in, back round, hands before the face, knees up. And everything a joint swallows. */
  function muscles(): void {
    const k = vigour;
    for (let j = 1; j < PARTS; j++) {
      const rate = 3 + 5 * k + 7 * limp * (FREE[OF[j]] ? 0.15 : 1);
      const p = PARENT[j], a = p * 3, b = j * 3; let tx = 0, ty = 0, tz = 0; if (k > 0.01) {
        const pull = PULL[j] * k; if (j === 4 || j === 6 || j === 8 || j === 11) { flexion(j); const e = pull * clamp(T[12] - BENT[j] * (0.75 + 0.5 * hash(j, seed)), -1.2, 1.2); tx = -T[9] * e; ty = -T[10] * e; tz = -T[11] * e; }
        else {
          between(p, j);
          const o = j * 4, x = -AIM[o], y = -AIM[o + 1], z = -AIM[o + 2], w = AIM[o + 3], e = T[16], f = T[17], g = T[18], h = T[19], s = (h * w - e * x - f * y - g * z < 0 ? -2 : 2) * pull * (0.7 + 0.6 * hash(j, seed + 9));
          rot(p, (h * x + e * w + f * z - g * y) * s, (h * y - e * z + f * w + g * x) * s, (h * z + e * y - f * x + g * w) * s, 0); tx = -T[0]; ty = -T[1]; tz = -T[2];
        }
      }
      const quick = Math.sqrt((W[b] - W[a]) ** 2 + (W[b + 1] - W[a + 1]) ** 2 + (W[b + 2] - W[a + 2]) ** 2), c = (1 - Math.exp(-(rate + 0.5 * quick) * DT)) / ((IT[p] + IT[j] + IA[p] + IA[j]) / 2); tx = tx * DT - c * (W[b] - W[a]);
      ty = ty * DT - c * (W[b + 1] - W[a + 1]); tz = tz * DT - c * (W[b + 2] - W[a + 2]); spin(j, tx, ty, tz); spin(p, -tx, -ty, -tz);
    }
  }

  /** Head, arms, legs and the back go numb one by one, each after it has been lying still for a moment. What still hangs in the air, an arm that stands on its elbow, has to come down first, with loose
   *  joints: only what rests on something can be tired. After a while all of him is, whatever still twitches. */
  const HEAVY = 2; let worn = 0; const NUMB = f64(PARTS), IDLE = f64(6), CHAINS = [[1], [2], [3, 4], [5, 6], [7, 8, 9], [10, 11, 12]], OF = new Uint8Array(PARTS), FREE = new Uint8Array(6), LEANS = f64(PARTS).fill(-9), TIP = f64(PARTS);
  CHAINS.forEach((c, g) => { for (const j of c) OF[j] = g; }); for (const j of [4, 6]) TIP[j] = Math.hypot(...sub(plan.end[j], middle[j]));
  function rest(): void {
    worn = tired >= 1 ? worn + DT : 0;
    for (let g = 0; g < 6; g++) {
      const c = CHAINS[g], e = c[c.length - 1], i = e * 3, v = V[i] * V[i] + V[i + 1] * V[i + 1] + V[i + 2] * V[i + 2]; FREE[g] = 0;
      if (g && tired > 0) { const l = TIP[e]; ground(X[i] + U[i] * l, X[i + 2] + U[i + 2] * l); FREE[g] = X[i + 1] + U[i + 1] * l - T[20] > (g === 1 ? 0.24 : 0.14) && age - LEANS[e] > 0.03 ? 1 : 0; }
      // and it pulls harder than its weight: that turns a twisted body over, which else would hold a leg up like a flagpole
      if (FREE[g] && g > 1 && tired > 0.2) {
        const l = g > 3, j = c[0]; YIELD[j] = Math.min(l ? 0.35 : 0.6, YIELD[j] + 0.7 * DT); if (l) YIELD[1] = Math.min(0.35, YIELD[1] + 0.7 * DT); for (let n = 0; n < c.length; n++) V[c[n] * 3 + 1] -= HEAVY * G * DT;
      }
      const late = worn - (FREE[g] ? 0.7 : 0); IDLE[g] = tired <= 0 || FREE[g] ? 0 : v < 0.04 ? IDLE[g] + DT : Math.max(0, IDLE[g] - 2 * DT);
      const k = Math.max(smooth(0.05, 0.5, late) + 2 * smooth(0.5, 1, late), tired * smooth(0.08, 0.35, IDLE[g])); for (let n = 0; n < c.length; n++) NUMB[c[n]] = k;
    }
  }

  /* ---------- a braid ---------- */
  const tail = plan.tail ?? [], TN = tail.length, TP = f64(TN * 3), TV = f64(TN * 3), LOCK = Float64Array.from(tail, (t, i) => (i ? Math.hypot(...sub(t.p, tail[i - 1].p)) : 0)), OWN: number[] = [], NEAR = f64(nb * 3), GROWS = TN > 1 ? unit(sub(tail[1].p, tail[0].p)) : [0, -1, 0];
  if (TN) { was.tail = f64(TN * 3); now.tail = f64(TN * 3); for (const p of [0, 1, 2, 3, 5]) for (let k = FROM[p]; k < FROM[p + 1]; k++) OWN.push(k); }
  /** How deep each of its points was within him in the picture before the fall, and how sharply it was bent: it is given time to come out of that, like everything else. */
  const HAD = f64(TN * nb), CURL = f64(TN);
  /** Where the balls are on which it may lie. */
  function own(): void { for (const k of OWN) { const b = PB[k], i = b * 3; rot(b, BL[k * 3], BL[k * 3 + 1], BL[k * 3 + 2], 0); NEAR[k * 3] = X[i] + T[0]; NEAR[k * 3 + 1] = X[i + 1] + T[1]; NEAR[k * 3 + 2] = X[i + 2] + T[2]; } }
  /** Where point i of the braid is while it sits firmly on the head, from the middle of the head. */
  const rooted = (i: number) => { const r = sub(tail[i].p, middle[PART.head]); rot(PART.head, r[0], r[1], r[2], 0); };
  /** It hangs on the head and is too light for him to feel. It drags through the air and lies down on the road, on his back or on a car. */
  function dangle(): void {
    if (!TN) return; const h = DT / LOCKS, H = PART.head * 3; rooted(0); const x1 = X[H] + T[0], y1 = X[H + 1] + T[1], z1 = X[H + 2] + T[2], x0 = TP[0], y0 = TP[1], z0 = TP[2]; TV[0] = (x1 - x0) / DT; TV[1] = (y1 - y0) / DT; TV[2] = (z1 - z0) / DT;
    rot(PART.head, GROWS[0], GROWS[1], GROWS[2], 0); const gx = T[0], gy = T[1], gz = T[2];
    own(); for (let t = 1; t <= LOCKS; t++) {
      // everything as it is at that moment: he goes on by a hand's breadth in a step, and so do cars
      const f = t / LOCKS, bx = (x1 - x0) * (1 - f), by = (y1 - y0) * (1 - f), bz = (z1 - z0) * (1 - f); TP[0] = x1 - bx; TP[1] = y1 - by; TP[2] = z1 - bz; for (let c = 0; c < C.n * 12; c++) C.m[c] = C.a[c] + (C.b[c] - C.a[c]) * f; let ax = gx, ay = gy, az = gz;
      for (let i = 1; i < TN; i++) {
        const o = i * 3, r = tail[i].r, px = TP[o], py = TP[o + 1], pz = TP[o + 2], air = Math.max(0, 1 - 0.12 * Math.hypot(TV[o], TV[o + 1], TV[o + 2]) * h), least = lerp(BENDS[i > 1 ? 1 : 0], CURL[i], give); let lies = false;
        for (let c = 0; c < 3; c++) TV[o + c] = TV[o + c] * air + (TV[o + c - 3] - TV[o + c]) * LAZY * h; TV[o + 1] -= G * h; let x = px + TV[o] * h, y = py + TV[o + 1] * h, z = pz + TV[o + 2] * h;
        for (let n = 0; n < 3; n++) {
          // as long as it is, and bent no sharper than hair bends
          let dx = x - TP[o - 3], dy = y - TP[o - 2], dz = z - TP[o - 1]; const l = 1 / (Math.sqrt(dx * dx + dy * dy + dz * dz) || 1e-9); dx *= l; dy *= l; dz *= l; const c = dx * ax + dy * ay + dz * az;
          if (c < least) { const ux = dx - c * ax, uy = dy - c * ay, uz = dz - c * az, s = Math.sqrt(1 - least * least) / (Math.sqrt(ux * ux + uy * uy + uz * uz) || 1e-9); dx = ax * least + ux * s; dy = ay * least + uy * s; dz = az * least + uz * s; }
          x = TP[o - 3] + dx * LOCK[i]; y = TP[o - 2] + dy * LOCK[i]; z = TP[o - 1] + dz * LOCK[i];
          for (const k of OWN) { const ex = x + bx - NEAR[k * 3], ey = y + by - NEAR[k * 3 + 1], ez = z + bz - NEAR[k * 3 + 2], q = Math.sqrt(ex * ex + ey * ey + ez * ez) || 1e-9, deep = BR[k] + r * 0.6 - q - HAD[i * nb + k] * give; if (deep > 0) { x += ex / q * deep; y += ey / q * deep; z += ez / q * deep; } }
          for (let c = 0; c < C.n; c++) { const d = distanceTo(shapes[C.kind[c]], C.m, c * 12, x, y, z, OUT) - r - CLOTH; if (d < 0) { x -= OUT[0] * d; y -= OUT[1] * d; z -= OUT[2] * d; } }
          for (const q of around[0].things) { const s = formOf(q); if (!s) continue; const d = distanceTo(s, (q.car ?? q.form)!.frame, 0, x, y, z, OUT, q.form?.k) - r; if (d < 0) { x -= OUT[0] * d; y -= OUT[1] * d; z -= OUT[2] * d; } }
          ground(x, z); const w = 1 / Math.sqrt(1 + T[21] * T[21] + T[22] * T[22]), deep = r - (y - T[20]) * w; if (deep > 0) { x -= T[21] * w * deep; y += w * deep; z -= T[22] * w * deep; lies = true; }
        }
        TP[o] = x; TP[o + 1] = y; TP[o + 2] = z; const rub = (lies ? 0.75 : 1) / h; TV[o] = (x - px) * rub; TV[o + 1] = (y - py) * rub; TV[o + 2] = (z - pz) * rub;
        ax = x - TP[o - 3]; ay = y - TP[o - 2]; az = z - TP[o - 1]; const l = 1 / (Math.sqrt(ax * ax + ay * ay + az * az) || 1e-9); ax *= l; ay *= l; az *= l;
      }
    }
  }

  /* ---------- one step ---------- */
  const mid = f64(3), vel = f64(3); let loose = 0;
  function measure(): void { mid.fill(0); vel.fill(0); for (let i = 0; i < PARTS; i++) for (let c = 0; c < 3; c++) { mid[c] += X[i * 3 + c] * mass[i] / total; vel[c] += V[i * 3 + c] * mass[i] / total; } }
  function publish(o: Pose): void { for (let i = 0; i < N; i++) { const h = hang[i]; rot(i, h[0], h[1], h[2], 0); for (let c = 0; c < 3; c++) o.p[i * 3 + c] = X[i * 3 + c] + T[c]; } o.q.set(Q); o.tail?.set(TP); }

  /** How fast part b has gone and turned since the beginning of this substep. */
  function pace(b: number, h: number, v_: Float64Array, w_: Float64Array): void {
    const i = b * 3, k = b * 4; v_[i] = (X[i] - X0[i]) / h; v_[i + 1] = (X[i + 1] - X0[i + 1]) / h; v_[i + 2] = (X[i + 2] - X0[i + 2]) / h;
    const x = Q[k], y = Q[k + 1], z = Q[k + 2], w = Q[k + 3], a = Q0[k], c = Q0[k + 1], d = Q0[k + 2], e = Q0[k + 3], s = (w * e + x * a + y * c + z * d < 0 ? -2 : 2) / h; w_[i] = (x * e - w * a - y * d + z * c) * s;
    w_[i + 1] = (y * e - w * c + x * d - z * a) * s; w_[i + 2] = (z * e - w * d - x * c + y * a) * s;
  }
  function substep(h: number, at: number): void {
    if (!first) held(); n = 0; beat = h; for (let c = 0; c < C.n * 12; c++) C.m[c] = C.a[c] + (C.b[c] - C.a[c]) * at;
    X0.set(X); Q0.set(Q);
    for (let b = first; b < parts; b++) {
      const i = b * 3, k = b * 4, v = Math.sqrt(V[i] * V[i] + V[i + 1] * V[i + 1] + V[i + 2] * V[i + 2]), drag = 1 - 0.004 * v * h; V[i] *= drag; V[i + 1] = V[i + 1] * drag - G * h; V[i + 2] *= drag; X[i] += V[i] * h;
      X[i + 1] += V[i + 1] * h; X[i + 2] += V[i + 2] * h;
      const ax = W[i] * h / 2, ay = W[i + 1] * h / 2, az = W[i + 2] * h / 2, x = Q[k], y = Q[k + 1], z = Q[k + 2], w = Q[k + 3]; Q[k] = x + ax * w + ay * z - az * y; Q[k + 1] = y - ax * z + ay * w + az * x;
      Q[k + 2] = z + ax * y - ay * x + az * w; Q[k + 3] = w - ax * x - ay * y - az * z; tidy(b);
    }
    V0.set(V); W0.set(W);
    if (!first) apart();
    HEAD.fill(-1); for (let b = first; b < parts; b++) tidy(b);
    // joints and what he touches have to stop what this has set going, not only what came along
    for (let b = 0; b < PARTS; b++) if (SHIFTED[b]) { SHIFTED[b] = 0; pace(b, h, V0, W0); }
    contacts(); XC.set(X); QC.set(Q); if (!first) settle(); carry(true); for (let b = first; b < parts; b++) { tidy(b); pace(b, h, V, W); } speeds(h);
  }

  /** Movement and height of the body, J. */
  function energy(): number {
    let e = 0;
    for (let b = 0; b < PARTS; b++) {
      const i = b * 3, m = mass[b], x = W[i], y = W[i + 1], z = W[i + 2], a = x * U[i] + y * U[i + 1] + z * U[i + 2], t = 1 / IT[b];
      e += m * (V[i] * V[i] + V[i + 1] * V[i + 1] + V[i + 2] * V[i + 2]) / 2 + m * G * X[i + 1] + (t * (x * x + y * y + z * z - a * a) + a * a / IA[b]) / 2;
    }
    return e;
  }
  /** Only a car and his own muscles can give him energy. Where he is wedged in and the corrections would, it is taken out again. */
  function temper(before: number): void {
    const more = energy() - before - 0.5; if (more <= 0) return; let e = 0; for (let i = 0; i < PARTS * 3; i++) e += mass[i / 3 | 0] * X[i] * (i % 3 === 1 ? G : 0);
    const moving = energy() - e, k = Math.sqrt(Math.max(0, 1 - more / Math.max(moving, 1e-6))); for (let i = 0; i < PARTS * 3; i++) { V[i] *= k; W[i] *= k; }
  }

  /** The step before this one begins where this one is. */
  function same(): void { was.p.set(now.p); was.q.set(now.q); if (TN) was.tail!.set(now.tail!); }
  /** Cars that may come near him or the board within the next tenth of a second. */
  function traffic(ms: number): void {
    const t = place.traffic, wide = 24 + (deck ? Math.hypot(X[B * 3] - mid[0], X[B * 3 + 2] - mid[2]) : 0); list.length = 0;
    if (t) for (let i = 0; i < t.count; i++) { const s = t.where(i, ms); if (s >= 0 && Math.abs(s - place.s) < wide) list.push(i); }
  }
  let ticks = 0, least = 4, brisk = 0;
  /** The cars at the beginning and at the end of this step. Returns how fast one of them closes in if it is nearly here. */
  function cars(ms: number): number {
    C.n = 0; let fast = 0; for (const i of list) {
      if (C.n >= CARS || !place.traffic!.pose(i, ms - DT * 1000, car)) continue; if (Math.hypot(car.x - mid[0], car.z - mid[2]) > 7 && (!deck || Math.hypot(car.x - X[B * 3], car.z - X[B * 3 + 2]) > 5)) continue;
      const o = C.n * 12; frameOf(car, C.a, o); if (!place.traffic!.pose(i, ms, car)) continue; frameOf(car, C.b, o); C.id[C.n] = i; C.kind[C.n] = car.kind; C.hit[C.n] = C.hard[C.n] = 0;
      for (let c = 0; c < 12; c++) C.v[o + c] = (C.b[o + c] - C.a[o + c]) / DT; C.n++;
      const near = (p: Float64Array, u: Float64Array, a: number, r: number) => {
        const x = C.v[o + 9] - u[a], y = C.v[o + 10] - u[a + 1], z = C.v[o + 11] - u[a + 2], v = Math.sqrt(x * x + y * y + z * z); if (distanceTo(shapes[car.kind], C.b, o, p[a], p[a + 1], p[a + 2], OUT) < r + v * DT) fast = Math.max(fast, v);
      };
      near(mid, vel, 0, 1); if (deck) near(X, V, B * 3, 0.55);
    } return fast;
  }

  /** How deep the parts from `from` to `to` are in car c when they are moved by o; the way out of the deepest spot into OUT. */
  function depth(c: number, from: number, to: number, o: P3): number {
    let most = -1, x = 0, y = 1, z = 0; const s = shapes[C.kind[c]];
    for (let b = from; b < to; b++) {
      if (distanceTo(s, C.b, c * 12, X[b * 3] + o[0], X[b * 3 + 1] + o[1], X[b * 3 + 2] + o[2], OUT) > REACH[b]) continue;
      for (let k = FROM[b]; k < FROM[b + 1]; k++) {
        rot(b, BL[k * 3], BL[k * 3 + 1], BL[k * 3 + 2], 0); const d = BR[k] + CLOTH - distanceTo(s, C.b, c * 12, X[b * 3] + T[0] + o[0], X[b * 3 + 1] + T[1] + o[1], X[b * 3 + 2] + T[2] + o[2], OUT);
        if (d > most) { most = d; x = OUT[0]; y = OUT[1]; z = OUT[2]; }
      }
    }
    OUT[0] = x; OUT[1] = y; OUT[2] = z; return most;
  }
  /** Steps are long at full speed, so he may be drawn within a car already when the fall begins. Then he goes back to where he touched it, against the way both of them move, or straight out if that is much shorter. */
  function outOf(from: number, to: number, i: number): void {
    for (let c = 0; c < C.n; c++) {
      if (depth(c, from, to, [0, 0, 0]) < 0.004) continue; const u: P3 = [V[i * 3] - C.v[c * 12 + 9], V[i * 3 + 1] - C.v[c * 12 + 10], V[i * 3 + 2] - C.v[c * 12 + 11]], l = Math.hypot(...u); let back = Infinity, out: P3 = [0, 0, 0], clear = false;
      if (l > 1) for (let s = 0; s < 1.2;) { const d = depth(c, from, to, mul(u, -s / l)); if (d < 0.002) { back = s; break; } s += Math.max(0.006, d * 0.7); }
      for (let n = 0; n < 40 && !clear; n++) { const d = depth(c, from, to, out); if (d < 0.002) clear = true; else out = add(out, mul([OUT[0], Math.max(0, OUT[1]), OUT[2]], d + 0.002)); }
      const go = back < Infinity && !(clear && Math.hypot(...out) < back * 0.4) ? mul(u, -back / l) : out; for (let b = from; b < to; b++) for (let a = 0; a < 3; a++) X[b * 3 + a] += go[a];
    }
  }

  return {
    X, V, W, Q, mass, mid, vel, total, touches, scrape, /** Light things he has just run over. */ met, cars: C, place, plan, deck,
    /** Substeps while nothing special happens; 2 are enough for somebody far away. */
    get least() { return least; }, set least(k) { least = k; },
    get age() { return age; },
    /** Seconds he has been lying still. */
    get still() { return calm; },
    /** Substeps of the last step. */
    get spent() { return loose; },
    /** 0..1 how much he does himself. */
    get vigour() { return vigour; }, set vigour(k) { vigour = k; },
    /** 0..1 how much more his joints swallow, for somebody who has nearly come to rest. */
    set limp(k: number) { limp = k; },
    /** 0..1 how tired he is: limbs that have come to rest stay as they are, and at the end the whole of him does. */
    set tired(k: number) { tired = k; },
    start(o: Start): void {
      age = 0; calm = quiet = 0; asleep = gone = false; first = 0; vigour = 0; limp = tired = worn = 0; NUMB.fill(0); IDLE.fill(0); FREE.fill(0); YIELD.fill(0); LEANS.fill(-9); seed = Math.floor(o.seed ?? 0); give = 1; ticks = 0;
      touches.length = 0; met.length = 0;
      known.clear(); KEY.fill(0x7fffffff); LAST.fill(-1); BL.set(usual); HA.set(HINGE0); OVER.fill(0); Q.set(o.at.q);
      for (let i = 0; i < N; i++) { tidy(i); const h = hang[i]; rot(i, h[0], h[1], h[2], 0); for (let c = 0; c < 3; c++) X[i * 3 + c] = o.at.p[i * 3 + c] - T[c]; }
      if (o.balls) for (let k = 0; k < NB; k++) {
        const i = slot[k], b = plan.balls[k].part; unrot(b, o.balls[k * 3] - X[b * 3], o.balls[k * 3 + 1] - X[b * 3 + 1], o.balls[k * 3 + 2] - X[b * 3 + 2], 0); BL[i * 3] = T[0]; BL[i * 3 + 1] = T[1]; BL[i * 3 + 2] = T[2];
      }
      for (let p = 0; p < N; p++) { let r = 0; for (let k = FROM[p]; k < FROM[p + 1]; k++) r = Math.max(r, Math.hypot(BL[k * 3], BL[k * 3 + 1], BL[k * 3 + 2]) + BR[k]); REACH[p] = r; }
      // every joint begins where it is drawn: neither a gap nor a wrong angle may pull on the first step
      for (let j = 1; j < PARTS; j++) {
        const p = PARENT[j], g = sub(plan.joint[j], middle[p]); rot(p, g[0], g[1], g[2], 0); const J = [0, 1, 2].map(c => (j < 3 ? (X[p * 3 + c] + T[c] + o.at.p[j * 3 + c]) / 2 : o.at.p[j * 3 + c]));
        unrot(p, J[0] - X[p * 3], J[1] - X[p * 3 + 1], J[2] - X[p * 3 + 2], 0); LA.set(T.subarray(0, 3), j * 3); unrot(j, J[0] - X[j * 3], J[1] - X[j * 3 + 1], J[2] - X[j * 3 + 2], 0); LB.set(T.subarray(0, 3), j * 3);
      }
      for (const j of HINGES) {
        // the axis of the bend that is drawn, or the usual one while the limb is nearly straight
        const p = PARENT[j], k = j * 12; rot(p, HA[k], HA[k + 1], HA[k + 2], 9); rot(p, HA[k + 6], HA[k + 7], HA[k + 8], 0); rot(j, HA[k + 9], HA[k + 10], HA[k + 11], 3);
        const a0: P3 = [T[9], T[10], T[11]], u: P3 = [T[0], T[1], T[2]], f: P3 = [T[3], T[4], T[5]], c = cross(u, f), s = Math.hypot(...c), axis = s > 0.17 && dot(c, a0) > 0 ? mul(c, 1 / s) : unit(sub(a0, mul(u, dot(a0, u))));
        unrot(p, ...axis, 0); HA.set(T.subarray(0, 3), k); unrot(j, ...axis, 0); HA.set(T.subarray(0, 3), k + 3);
        flexion(j); OVER[j * 2] = Math.max(0, FLEX[0] - T[12]); OVER[j * 2 + 1] = Math.max(0, T[12] - FLEX[1]);
      }
      for (const j of SOCKETS) { swing(j); OVER[j * 2] = Math.max(0, T[8] - T[9]); OVER[j * 2 + 1] = Math.max(0, Math.abs(T[10]) - TWIST[j]); }
      BY.fill(0); n = 0; segments(); for (let i = 0; i < NP; i++) { closest(PE[i], PF[i]); SLACK[i] = Math.max(0, thick(PE[i], T[4]) + thick(PF[i], T[5]) - T[3]); }
      for (let l = 0; l < NL; l++) LONG[l] = Math.hypot(SEG[l * 6] - SEG[l * 6 + 3], SEG[l * 6 + 1] - SEG[l * 6 + 4], SEG[l * 6 + 2] - SEG[l * 6 + 5]) + 2 * Math.max(thick(l, 0), thick(l, 1));
      V.fill(0); W.fill(0); measure(); const s = o.spin ?? [0, 0, 0];
      for (let i = 0; i < PARTS; i++) { const r: P3 = [X[i * 3] - mid[0], X[i * 3 + 1] - mid[1], X[i * 3 + 2] - mid[2]]; V.set(add(o.v, cross(s, r)), i * 3); W.set(s, i * 3); } V.set(o.board?.v ?? o.v, B * 3);
      W.set(o.board?.spin ?? [0, 0, 0], B * 3); measure();
      const from = [X[6], X[7], X[8]]; place.look(mid[0], mid[2]); traffic(o.ms); if (list.length) { cars(o.ms); outOf(0, PARTS, 0); if (deck) outOf(B, N, B); C.n = 0; measure(); }
      for (let p = 0; p < parts; p++) for (let k = FROM[p]; k < FROM[p + 1]; k++) { rot(p, BL[k * 3], BL[k * 3 + 1], BL[k * 3 + 2], 0); const x = X[p * 3] + T[0], y = X[p * 3 + 1] + T[1]; ground(x, X[p * 3 + 2] + T[2]); SUNK[k] = clamp(BR[k] - (y - T[20]) / Math.sqrt(1 + T[21] * T[21] + T[22] * T[22]), 0, 0.12); }
      survey(around[0], mid[0], mid[2], 1.6); shown[0] = shown[1] = false; rails();
      for (let i = 0; i < TN; i++) { rooted(i); for (let c = 0; c < 3; c++) { TP[i * 3 + c] = o.at.tail && i ? o.at.tail[i * 3 + c] + X[6 + c] - from[c] : X[6 + c] + T[c]; TV[i * 3 + c] = V[6 + c]; } }
      if (TN) {
        own(); rot(PART.head, GROWS[0], GROWS[1], GROWS[2], 0); let a: P3 = [T[0], T[1], T[2]]; const at = (i: number) => [TP[i * 3], TP[i * 3 + 1], TP[i * 3 + 2]] as P3;
        for (let i = 1; i < TN; i++) { const b = unit(sub(at(i), at(i - 1))); CURL[i] = Math.min(BENDS[i > 1 ? 1 : 0], a[0] * b[0] + a[1] * b[1] + a[2] * b[2]); a = b; for (const k of OWN) HAD[i * nb + k] = Math.max(0, BR[k] + tail[i].r * 0.6 - Math.hypot(TP[i * 3] - NEAR[k * 3], TP[i * 3 + 1] - NEAR[k * 3 + 1], TP[i * 3 + 2] - NEAR[k * 3 + 2])); }
      }
      publish(now); same();
    },
    /** Goes on by one step of 1/120 s, to the race clock `ms`. */
    step(ms: number): void {
      same(); touches.length = 0; met.length = 0; age += DT; scrape[0].slip = scrape[0].press = scrape[1].slip = scrape[1].press = 0; const i = B * 3;
      if (ticks++ % 12 === 0) { place.look(mid[0], mid[2]); traffic(ms); } const fast = cars(ms); loose = 0; if (C.n) asleep = gone = false; if (asleep && (gone || !deck)) { calm += DT; return; }
      first = asleep ? B : 0; if (deck) { survey(around[1], X[i], X[i + 2], 0.8); } if (!first) { survey(around[0], mid[0], mid[2], 1.6); rails(); eased = smooth(0, 0.12, age); rubs = (place.surface === 'grass' ? 1.2 : place.surface === 'gravel' ? 1.05 : 1) * eased; }        // what stood or slid on the road a moment ago is not torn away from under him
      give = 1 - smooth(0, 0.4, age); if (!first) {
        segments(); live = 0;
        for (let k = 0; k < NP; k++) {
          const e = PE[k], f = PF[k], a = e * 6, c = f * 6, x = SEG[a] + SEG[a + 3] - SEG[c] - SEG[c + 3], y = SEG[a + 1] + SEG[a + 4] - SEG[c + 1] - SEG[c + 4], z = SEG[a + 2] + SEG[a + 5] - SEG[c + 2] - SEG[c + 5], r = LONG[e] + LONG[f] + 0.2;
          if (x * x + y * y + z * z < r * r) LIVE[live++] = k;
        }
        muscles(); rest();
      } const had = first ? 0 : energy();
      const k = clamp(Math.ceil(Math.max(fast, brisk) * DT / 0.016), least, fast > 0 ? 24 : 8), h = DT / k; for (let i = 0; i < k; i++) substep(h, (i + 1) / k); loose = k; let pushed = false;
      for (let c = 0; c < C.n; c++) if (C.hit[c] > 0) pushed = true; if (!first && !pushed) temper(had); if (!first) clear();
      measure(); if (!first) dangle(); publish(now); brisk = 0; for (let b = 0; b < PARTS * 3; b += 3) { const x = V[b] - vel[0], y = V[b + 1], z = V[b + 2] - vel[2]; brisk = Math.max(brisk, x * x + y * y + z * z); } brisk = Math.sqrt(brisk);
      // still is who has not really moved for a while, whatever flickers from one step to the next; and who only creeps in the end may stop
      calm += DT; const lax = 6e-4 + 4e-3 * clamp01(worn);
      for (let b = 0; b < PARTS && calm > 0; b++) {
        const p = now.p, l = laid.p, q = now.q, m = laid.q, i = b * 3, k = b * 4, x = p[i] - l[i], y = p[i + 1] - l[i + 1], z = p[i + 2] - l[i + 2];
        if (x * x + y * y + z * z > lax || Math.abs(q[k] * m[k] + q[k + 1] * m[k + 1] + q[k + 2] * m[k + 2] + q[k + 3] * m[k + 3]) < 0.997) { calm = 0; l.set(p); m.set(q); }
      }
      if (calm > 0.4 && !asleep) { asleep = true; for (let i = 0; i < PARTS * 3; i++) V[i] = W[i] = 0; }
      quiet = deck && Math.hypot(V[i], V[i + 1], V[i + 2]) + 0.1 * Math.hypot(W[i], W[i + 1], W[i + 2]) < 0.12 ? quiet + DT : 0; if (quiet > 0.5) { gone = true; V.fill(0, i); W.fill(0, i); }
    },
    /** Every part f of the way (0..1) between the last two steps. */
    pose(f: number, o: Pose): Pose {
      for (let i = 0; i < o.p.length; i++) o.p[i] = was.p[i] + (now.p[i] - was.p[i]) * f; if (TN) { o.tail ??= f64(TN * 3); for (let i = 0; i < TN * 3; i++) o.tail[i] = was.tail![i] + (now.tail![i] - was.tail![i]) * f; }
      for (let i = 0; i < N * 4; i += 4) {
        const a = was.q, b = now.q, s = a[i] * b[i] + a[i + 1] * b[i + 1] + a[i + 2] * b[i + 2] + a[i + 3] * b[i + 3] < 0 ? -f : f, x = a[i] * (1 - f) + b[i] * s, y = a[i + 1] * (1 - f) + b[i + 1] * s,
          z = a[i + 2] * (1 - f) + b[i + 2] * s, w = a[i + 3] * (1 - f) + b[i + 3] * s, l = 1 / Math.sqrt(x * x + y * y + z * z + w * w);
        o.q[i] = x * l; o.q[i + 1] = y * l; o.q[i + 2] = z * l; o.q[i + 3] = w * l;
      }
      return o;
    },
    /** Gives the whole body a speed and a spin about its middle on top of what it has. The board goes its own way. Who lies still is only woken by a real push. */
    shove(x: number, y: number, z: number, a = 0, b = 0, c = 0): void {
      if (x * x + y * y + z * z > 0.06) { asleep = false; calm = 0; } if (asleep) return;
      for (let i = 0; i < PARTS * 3; i += 3) {
        const rx = X[i] - mid[0], ry = X[i + 1] - mid[1], rz = X[i + 2] - mid[2]; V[i] += x + b * rz - c * ry; V[i + 1] += y + c * rx - a * rz; V[i + 2] += z + a * ry - b * rx; W[i] += a; W[i + 1] += b; W[i + 2] += c;
      }
      measure();
    },
    /** Spin of the whole body about its middle, rad/s, as if it were stiff. */
    turning(o: Float64Array): Float64Array {
      let lx = 0, ly = 0, lz = 0, a = 0, b = 0, c = 0, d = 0, e = 0, f = 0; for (let j = 0; j < PARTS; j++) {
        const i = j * 3, m = mass[j], x = X[i] - mid[0], y = X[i + 1] - mid[1], z = X[i + 2] - mid[2], vx = (V[i] - vel[0]) * m, vy = (V[i + 1] - vel[1]) * m, vz = (V[i + 2] - vel[2]) * m, t = 1 / IT[j], k = 1 / IA[j] - t,
          ux = U[i], uy = U[i + 1], uz = U[i + 2], w = k * (ux * W[i] + uy * W[i + 1] + uz * W[i + 2]), r = m * (x * x + y * y + z * z) + t;
        lx += y * vz - z * vy + t * W[i] + w * ux; ly += z * vx - x * vz + t * W[i + 1] + w * uy; lz += x * vy - y * vx + t * W[i + 2] + w * uz; a += r - m * x * x + k * ux * ux; b += k * ux * uy - m * x * y;
        c += k * ux * uz - m * x * z; d += r - m * y * y + k * uy * uy; e += k * uy * uz - m * y * z; f += r - m * z * z + k * uz * uz;
      }
      const p = d * f - e * e, q = c * e - b * f, r = b * e - c * d, k = 1 / (a * p + b * q + c * r); o[0] = (p * lx + q * ly + r * lz) * k; o[1] = (q * lx + (a * f - c * c) * ly + (b * c - a * e) * lz) * k;
      o[2] = (r * lx + (b * c - a * e) * ly + (a * d - b * b) * lz) * k; return o;
    },
    /** By how much the joint that is worst off is beyond what it can do, rad. For tests. */
    strain(): number {
      let most = 0; for (const j of SOCKETS) { swing(j); most = Math.max(most, T[8] - T[9] - OVER[j * 2] * give - YIELD[j], Math.abs(T[10]) - TWIST[j] - OVER[j * 2 + 1] * give - YIELD[j]); }
      for (const j of HINGES) {
        flexion(j); const k = j * 12, f = T[12] < -2 ? T[12] + 2 * Math.PI : T[12]; rot(j, HA[k + 3], HA[k + 4], HA[k + 5], 0);
        most = Math.max(most, f - FLEX[1] - OVER[j * 2 + 1] * give, FLEX[0] - f - OVER[j * 2] * give, Math.acos(clamp(T[0] * T[9] + T[1] * T[10] + T[2] * T[11], -1, 1)));
      }
      return most;
    },
    /** Movement and height of the body, J: falls all the time, but for cars and a little for his own muscles. */
    energy,
    /** Height of the ground under (x, z), from what is remembered. */
    floor(x: number, z: number): number { ground(x, z); return T[20]; },
    /** Moves everything without changing any speed. */
    carry(x: number, y: number, z: number, board = true): void { for (let i = 0; i < (board ? N : PARTS) * 3; i += 3) { X[i] += x; X[i + 1] += y; X[i + 2] += z; } for (let i = 0; i < TN * 3; i += 3) { TP[i] += x; TP[i + 1] += y; TP[i + 2] += z; } measure(); publish(now); same(); },
    /** Balls in the world, x y z r each, in the order of the plan, then those of the board. An array that is large enough for them is used again. */
    balls(given?: Float64Array): Float64Array {
      const o = given && given.length >= nb * 4 ? given : f64(nb * 4);
      for (let p = 0; p < N; p++) for (let k = FROM[p]; k < FROM[p + 1]; k++) {
        rot(p, BL[k * 3], BL[k * 3 + 1], BL[k * 3 + 2], 0); const i = (k < NB ? order[k] : k) * 4; o[i] = X[p * 3] + T[0]; o[i + 1] = X[p * 3 + 1] + T[1]; o[i + 2] = X[p * 3 + 2] + T[2]; o[i + 3] = BR[k];
      }
      return o;
    },
  };
}
