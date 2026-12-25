/** A fall from the first moment to the last: the body of body.ts, what its muscles do meanwhile, and the throw by a car. This is what the game talks to.
 *
 *    const shapes = readShapes(await decodePng(bytes of world/cars.png)) ?? boxShapes();      // once for all (shapes.ts)
 *    const place = roadPlace(track, land, hazards, traffic, s);                   // once for each rider, it remembers where he is (place.ts)
 *    const fall = createFall(plan, deckOf(gear, who), place, shapes);              // once for each rider; allocates everything
 *    fall.start({ at, balls, ms, v, seed });                                       // `at` and `balls` from the drawn bones (engine/parts.ts) or from standing(); v = his speed in the world, m/s; copied
 *    fall.step(ms);                                                                // every 1/120 s of the race clock: goes on to ms; the cars are looked up at ms and one step before
 *    fall.pose(f, pose);                                                           // thirteen parts and the board, f = 0..1 between the last two steps: draw this with link.bones() and link.board()
 *    fall.mid, fall.vel, fall.high, fall.still                                     // where his middle is, how fast, how high above the ground, for how long he has been lying still
 *    fall.touches, fall.scrape, fall.met, fall.hit                                 // what happened in this step, for sound, dust, sparks, flying cones, and for the car that hit him
 *    fall.lead(x, foot, z, vx, vy, vz)                                             // before a step, for riders of other clients: toward where his own client says he is
 *
 *  Same start, same steps, same cars: same fall, on every machine. A second start() begins a new one. Somebody far away gets least = 2.
 *
 *  A hit by a car: for two steps the solver alone decides. What it says is honest, and mostly that he now drives up the road ahead of the car, which would then roll over him. So his flight as a
 *  whole gets another speed and another spin, once, by the smallest change that brings him clear of this car, whose way is known: over it if he meets it where it is low, else to the side with more
 *  room, never across a rail. He is led to that speed for as long as the car touches him or he slides over its glass and roof, a third of a second at most; then he is free again. Arms, legs and
 *  all later touches are plain physics. A rail, a tree or a rock that he meets at speed throws him back a little (RECOIL). */
import type { CarView } from './types.ts';
import { clamp, hash, lerp, smooth } from './math.ts';
import { createBody, type Body, type Deck, type P3, type Plan, type Pose, type Start } from './body.ts';
import type { Place } from './place.ts';
import { distanceTo, frameOf, topAt, type Shapes } from './shapes.ts';
import { DT, G } from './tuning.ts';

/** A car has hit him hard: which one, how hard (m/s), where, and what became of it. */
export interface CarHit { car: number; hard: number; x: number; y: number; z: number; way: 'over' | 'aside' | 'free' }
/** Never higher than this above the ground (a slow hit lifts him less, down to `low`), never farther than this in one flight, never faster round than this. */
export const LIMITS = { high: 4.6, low: 2.7, far: 25, spin: 8.5 } as const;
/** Height of the middle of somebody who stands on his board. What the game and other clients are told of somebody who falls is the place so far below his middle, or on the ground. */
export const MIDDLE = 0.9;
/** Steps in which the solver alone decides, the longest time he is led, by the bumper and on the way over a windscreen and a roof, and until a car may throw him again, s. */
const HONEST = 2, LED = 0.13, SLID = 0.32, AGAIN = 0.7;
const LOOK = 0.04, AHEAD = 105;                                // his way and that of the car are compared at these times, until he lies still for sure
/** Steps after which it is clear what a rail, a tree or a rock has taken from him, the share of it that throws him back and the share that throws him up, and the most of both, m/s. */
const FELT = 4, BACK = 0.3, UP = 0.17, RECOIL = [4.2, 2.6] as const;
/** How hard somebody may be led to where his own client says he is, at first and later, m/s2. */
const GUIDE = [38, 11] as const;
/** Slowing down on the ground, m/s2: sliding flat, and tumbling with jumps in between. */
const DRAG = [12, 6];

/** Slope between two sides; where one of them is an edge or a wall, only the other counts. */
const tilt = (a: number, b: number): number => (Math.abs(a - b) > 0.5 ? (Math.abs(a) < Math.abs(b) ? a : b) : (a + b) / 2);

export type Fall = ReturnType<typeof createFall>;
export function createFall(plan: Plan, deck: Deck | null, place: Place, shapes: Shapes) {
  const body: Body = createBody(plan, deck, place, shapes), { mid, vel } = body, spin = new Float64Array(3), out = new Float64Array(3), frames = new Float64Array(AHEAD * 12), there = new Uint8Array(AHEAD);
  const car = { id: 0, kind: 'wagon', tint: 0, x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0, s: 0, d: 0, speed: 0, steer: 0, wheel: 0 } as CarView;
  /** The hit that is going on: with which car, since how many steps, his speed before it; and the lead he gets. */
  let struck = -1, since = 0, last = -9, by = -1, led = 0, free = 0, over1 = false, hurt = 0, down = 0, slow = 0, tired = 0, seed = 0, top: number = LIMITS.high, hit: CarHit | null = null;
  /** The same for something firm: steps until it is clear, when the last one was, his speed before it. */
  let recoil = 0, stopped = -9, thrown = false; const came: [number, number, number] = [0, 0, 0];
  /** Place and speed that somebody else has told, see lead(). */
  let told = false, owed = 0; const truth = new Float64Array(6);
  const before: [number, number, number] = [0, 0, 0], slope: [number, number] = [0, 0], goal = new Float64Array(6);

  /** Way of the car from now on, at the times that are looked at. */
  function foresee(i: number, ms: number): CarView['kind'] { there.fill(0); let kind: CarView['kind'] = 'wagon'; for (let k = 0; k < AHEAD; k++) if (place.traffic!.pose(i, ms + (k + 1) * LOOK * 1000, car)) { frameOf(car, frames,
    k * 12); there[k] = 1; kind = car.kind; } return kind; }
  /** How much room is left at the narrowest moment if he flies off with the speed v: flight, landing and sliding on until he lies still, against the way of the car. Below zero they meet. How fast a
   *  slide ends nobody knows beforehand, so a short and a long one have to be clear; how much both of them have to spare is left in `spare`. Who goes over a bonnet still touches the windscreen and
   *  the edge of the roof while he climbs: they lift him. */
  let lx = 0, lz = 0, spare = 0; const slide = new Float64Array(8);
  function margin(kind: CarView['kind'], v: P3, near: number, wide: number, slopeX: number, slopeZ: number, climbs = false): number {
    const s = shapes[kind], x0 = mid[0], z0 = mid[2], h0 = body.floor(x0, z0); let x = x0, y = mid[1], z = z0, vy = v[1], flying = true, least = 9, gone = 0; spare = 9;
    for (let k = 0; k < AHEAD; k++) {
      const o = k * 12, t = (k + 1) * LOOK, need = Math.min(flying ? 0.38 : wide, climbs ? 1.25 * t - 0.04 : near + 2.4 * t); let ahead = 0;
      if (flying) {
        vy -= G * LOOK; y += (vy + G * LOOK / 2) * LOOK; x += v[0] * LOOK; z += v[2] * LOOK;
        if (y < h0 + slopeX * (x - x0) + slopeZ * (z - z0) + 0.3 && vy < 0) { flying = false; lx = x; lz = z; for (let n = 0; n < 8; n += 4) { slide[n] = x; slide[n + 1] = z; slide[n + 2] = v[0]; slide[n + 3] = v[2]; } }
      }
      if (flying) { if (!there[k]) continue; least = Math.min(least, distanceTo(s, frames, o, x, y, z, out) - need); ahead = (x - frames[o + 9]) * frames[o + 6] + (z - frames[o + 11]) * frames[o + 8]; }
      else for (let n = 0; n < 8; n += 4) {
        const u = Math.hypot(slide[n + 2], slide[n + 3]), q = Math.max(0, 1 - DRAG[n / 4] * LOOK / (u || 1)); slide[n + 2] *= q; slide[n + 3] *= q;
        const a = slide[n] += slide[n + 2] * LOOK, b = slide[n + 1] += slide[n + 3] * LOOK; if (!there[k]) continue;
        const d = distanceTo(s, frames, o, a, h0 + slopeX * (a - x0) + slopeZ * (b - z0) + 0.2, b, out); least = Math.min(least, d - need); spare = Math.min(spare, d - wide);
        ahead = Math.max(ahead, (a - frames[o + 9]) * frames[o + 6] + (b - frames[o + 11]) * frames[o + 8]);
      }
      if (there[k] && ahead < s.min[2] - 1 && ++gone > 2) break;                               // it has passed him
    } if (flying) { lx = x; lz = z; for (let n = 0; n < 8; n += 4) { slide[n] = x; slide[n + 1] = z; } } return least;
  }

  /** The smallest change of his flight that keeps believable limits and brings him clear of car i. */
  function throwOff(i: number, ms: number, slot: number): void {
    // the way of the car, and its left
    const kind = foresee(i, ms), s = shapes[kind], C = body.cars, o = slot * 12, M = C.b, U = [C.v[o + 9], C.v[o + 10], C.v[o + 11]] as const, u = Math.hypot(U[0], U[2]) || 1e-6, fx = u > 0.5 ? U[0] / u : M[o + 6],
      fz = u > 0.5 ? U[2] / u : M[o + 8], sx = fz, sz = -fx;
    const px = mid[0] - M[o + 9], py = mid[1] - M[o + 10], pz = mid[2] - M[o + 11], left = px * M[o] + py * M[o + 1] + pz * M[o + 2], up = px * M[o + 3] + py * M[o + 4] + pz * M[o + 5],
      front = px * M[o + 6] + py * M[o + 7] + pz * M[o + 8] - s.max[2];
    const along = (v: ArrayLike<number>) => v[0] * fx + v[2] * fz, aside = (v: ArrayLike<number>) => v[0] * sx + v[2] * sz, floor = body.floor(mid[0], mid[2]), high = mid[1] - floor, [slopeX, slopeZ] = slope;
    const d0 = distanceTo(s, M, o, mid[0], mid[1], mid[2], out), near = clamp(d0, 0.1, 0.3) - 0.04, closing = Math.max(0, u - along(before)), chance = (n: number) => hash(n, seed) * 2 - 1;
    top = lerp(LIMITS.low, LIMITS.high, smooth(8, 42, closing)) + 0.25 * chance(6);
    /** Up to what upward speed he stays below the limit. */
    const most = Math.sqrt(2 * G * Math.max(0.3, top - high)), timeUp = (v: number) => (v + Math.sqrt(v * v + 2 * G * Math.max(0, high - 0.3))) / G;
    /** A speed within the limits; `y` is reckoned against the ground, which rises under him when he flies up the road. */
    const keep = (x: number, y: number, z: number): [number, number, number] => {
      const v = Math.min(y, most), h = Math.hypot(x, z), far = LIMITS.far / Math.max(0.3, timeUp(v)), q = h > far ? far / h : 1; return [x * q, v + (slopeX * x + slopeZ * z) * q, z * q];
    };
    // a hit that changes his way by much also lifts him
    const blow = Math.hypot(vel[0] - before[0], vel[1] - before[1], vel[2] - before[2]), lift = blow > 4 && high > 0.4 ? clamp(0.09 * closing + 0.12 * blow, 1.2, 4.2) * (1 + 0.15 * chance(1)) : -9;
    const honest = keep(vel[0], Math.max(lift, vel[1] - slopeX * vel[0] - slopeZ * vel[2]), vel[2]), frontal = front > -0.6 && Math.abs(left) < s.max[0] * 0.8; let best: [number, number, number] = honest, way: CarHit['way'] = 'free';
    /** Free ground from the landing to both ends of the slide, and no rail on the way. */
    const ground = (): number => {
      let bad = 0;
      for (const [x, z] of [[lx, lz], [slide[0], slide[1]], [slide[4], slide[5]]]) { place.look(x, z); const l = Math.min(place.left, place.right); if (l < 0.3) bad = Math.max(bad, place.fences.length ? 9 : 0.4 * (0.3 - l)); }
      place.look(mid[0], mid[2]); return bad;
    };
    if (frontal && closing > 10 || margin(kind, honest, near, 0.6, slopeX, slopeZ) < 0 || ground() > 1) {
      // how high the car is where he meets it, and how much of him is above that
      let nose = 0; for (let x = -0.25; x < 0.3; x += 0.25) for (let z = 0.1; z < 1; z += 0.2) nose = Math.max(nose, topAt(s, left + x, s.max[2] - z)); let above = 0;
      for (let p = 0; p < 13; p++) { const y = (body.X[p * 3] - M[o + 9]) * M[o + 3] + (body.X[p * 3 + 1] - M[o + 10]) * M[o + 4] + (body.X[p * 3 + 2] - M[o + 11]) * M[o + 5]; if (y > nose - 0.05) above += body.mass[p] / body.total; }
      const over = nose > 0.2 && nose < 1.25 && nose - up < 0.6 && up > 0.4 && frontal && closing > 7;
      // where the hit itself would like to send him: what is above the bonnet keeps its way, the rest is taken along
      const keepsOn = over ? 0.5 + 0.5 * above : 0, wantF = over ? clamp(lerp(u * 0.9, along(before) * 0.8, keepsOn), -13, u - 5.5) : u + 1.5 + 1.5 * hash(3, seed),
        wantUp = Math.min(most, (over ? clamp(2.6 + 0.16 * closing, 3.6, 7.6) : clamp(1.5 + 0.14 * closing, 2, 6) * (up < 0.4 ? 0.75 : 1)) * (1 + 0.08 * chance(1)));
      const wantS = clamp(left * 1.4 + aside(before) * 0.4 + 0.6 * chance(2), -3.5, 3.5); let least = Infinity, fallback: [number, number, number] = honest, room = -Infinity;
      const list: { v: [number, number, number]; cost: number; way: CarHit['way'] }[] = [];
      /** What a throw costs: how far it is from what suits this hit, and for all but hard hits how far from what the solver said. Nobody flies straight up and down. */
      const gentle = !(frontal && closing > 10), add = (f: number, l: number, y: number, cost: number, way: CarHit['way']) => {
        const v = keep(fx * f + sx * l, y, fz * f + sz * l); list.push({ v, cost: cost + (Math.max(0, 7.5 - Math.hypot(f, l)) / 3) ** 2 + (gentle ? ((v[0] - honest[0]) ** 2 + (v[1] - honest[1]) ** 2 + (v[2] - honest[2]) ** 2) / 50 : 0), way });
      };
      if (gentle) for (const side of [1, -1]) for (const l of [0.8, 1.6, 2.6, 4, 6]) for (const dy of [0, 1.5])
        list.push({ v: keep(honest[0] + sx * side * l, honest[1] - slopeX * honest[0] - slopeZ * honest[2] + dy, honest[2] + sz * side * l), cost: (l / 2.5) ** 2 + (dy / 2) ** 2 + (Math.sign(left) !== side ? 0.8 : 0), way: 'aside' });
      if (over) for (const df of [0, -2, -4, 2, 4, -7]) for (let y = wantUp; y <= most + 0.01; y += 0.5) for (const dl of [0, 1.5, -1.5, 3, -3]) if (u - wantF - df >= 5)
        add(wantF + df, wantS + dl, y, (df / 4) ** 2 + ((y - wantUp) / 2) ** 2 + (dl / 3) ** 2, 'over');
      for (const side of [1, -1]) for (let l = 3; l <= 9; l += 0.75) for (const df of [0, 2, 4]) for (const dy of [0, 1.2, 2.4]) if (wantUp + dy <= most)
        add((over ? u + 2 : wantF) + df, side * l, (over ? wantUp * 0.7 : wantUp) + dy, (over ? 6 : 0) + ((l - 3) / 2.5) ** 2 + (df / 3) ** 2 + (dy / 2) ** 2 + (Math.sign(left) !== side ? 0.8 + 1.5 * Math.abs(left) : 0), 'aside');
      list.sort((a, b) => a.cost - b.cost);
      for (const c of list) {
        if (c.cost > least) break; const m = margin(kind, c.v, near, 0.85, slopeX, slopeZ, c.way === 'over'); if (m < 0) { if (m > room) { room = m; fallback = c.v; } continue; }
        const g = ground(), sum = c.cost + g + 2 * Math.max(0, 1.2 - spare) ** 2; if (g < 9 && sum < least) { least = sum; best = c.v; way = c.way; }
      }
      if (least === Infinity) { best = fallback; way = 'aside'; }
    }
    if (told) { const d = (c: number) => clamp((truth[c] - mid[c]) * 2.5, -5, 5); best = keep(truth[3] + d(0), Math.max(lift, truth[4] + d(1) - slopeX * truth[3] - slopeZ * truth[5]), truth[5] + d(2)); way = 'free'; }
    // he goes round forward over a bonnet, sideways off a corner; what the hit gave him counts first
    body.turning(spin);
    const wide = Math.hypot(spin[0], spin[1], spin[2]), want = way === 'over' ? 5.2 + 1.2 * chance(4) : way === 'aside' ? 4 : 0, ax = -fz, az = fx, has = spin[0] * ax + spin[2] * az,
      more = way === 'over' ? Math.max(0, want - has) : 0, tilt = way === 'aside' ? Math.max(0, want - wide) * Math.sign(aside(best) || 1) : 0;
    goal[3] = spin[0] + ax * more + fx * tilt * 0.8; goal[4] = spin[1] * 0.8 + 1.4 * chance(5) * (way === 'free' ? 0 : 1); goal[5] = spin[2] + az * more + fz * tilt * 0.8;
    const w = Math.hypot(goal[3], goal[4], goal[5]), q = w > LIMITS.spin ? LIMITS.spin / w : 1; goal[3] *= q; goal[4] *= q; goal[5] *= q;
    goal[0] = best[0]; goal[1] = best[1]; goal[2] = best[2]; led = (over1 = way === 'over') ? SLID : LED; by = i; last = body.age; free = 0; if (hit) hit.way = way;
  }

  /** A windscreen may throw him up again, but never out of sight: of the speed upward that this step has given him he keeps what takes him to the limit. `had` is what he had before it. Nothing else may be taken
   *  from him here: where the ground falls away below him he is far above it at once, and would be shot down. */
  function hold(had: number): boolean {
    const up = vel[1] - slope[0] * vel[0] - slope[1] * vel[2], most = Math.sqrt(2 * G * Math.max(0.1, top - mid[1] + body.floor(mid[0], mid[2]))), off = Math.min(up - most, vel[1] - had + G * DT); if (off <= 0) return false; body.shove(0, -off, 0); return true;
  }

  return {
    body, mid, vel, get touches() { return body.touches; }, get scrape() { return body.scrape; }, get met() { return body.met; }, get still() { return body.still; }, get age() { return body.age; },
    /** The car that has begun to hit him in this step or, once its throw is decided, has thrown him; null most of the time. */
    get hit() { return hit; },
    /** In this step something firm, a rail, a tree or a rock, has thrown him back. */
    get recoil() { return thrown; },
    /** Metres of his middle above the ground. */
    get high() { return mid[1] - body.floor(mid[0], mid[2]); },
    /** Substeps while nothing special happens: 4, or 2 for somebody far away. */
    set least(n: number) { body.least = n; },
    start(o: Start): void { body.start(o); struck = by = -1; since = 0; last = -9; led = 0; free = 0; hurt = 0; down = slow = tired = 0; hit = null; seed = Math.floor(o.seed ?? 0); top = LIMITS.high; recoil = 0; stopped = -9; told = false; owed = 0; },
    step(ms: number): void {
      const had = vel[1]; hit = null; thrown = false; if (struck < 0) for (let c = 0; c < 3; c++) before[c] = vel[c];
      if (body.age > 0) { const x = mid[0], z = mid[2], h = body.floor(x, z); slope[0] = tilt(body.floor(x + 1, z) - h, h - body.floor(x - 1, z)); slope[1] = tilt(body.floor(x, z + 1) - h, h - body.floor(x, z - 1)); }
      // muscles: a moment of surprise, then he makes himself small and holds his arms before his head; they give in with the first blows and as he slows down
      const age = body.age, speed = Math.hypot(vel[0], vel[1], vel[2]), high = body.age > 0 ? mid[1] - body.floor(mid[0], mid[2]) : 1; slow = speed < 0.6 ? slow + DT : 0; const lies = high < 0.5 || slow > 0.25;
      down = high < 0.65 || lies ? Math.min(1, down + DT / 0.35) : Math.max(0, down - DT / 0.2); const calm = down * (1 - smooth(0.6, 3.5, speed));
      // on his head and one foot he does not lie yet: joints that were stiff now would hold him up like a trestle
      const X = body.X, prop = body.age > 0 ? smooth(0.28, 0.42, Math.max(X[1] - body.floor(X[0], X[2]), X[4] - body.floor(X[3], X[5]))) : 1;
      const late = smooth(1.6, 3, age - hurt);
      // he tips over to one side
      if (prop * calm > 0.1 && speed < 2) { const x = X[3] - X[0], z = X[5] - X[2], l = Math.hypot(x, z), k = 6 * prop * calm * (1 - late) * DT * (hash(7, seed) < 0.5 ? -1 : 1) / l; if (l > 0.1) body.shove(0, 0, 0, x * k, 0, z * k); }
      body.vigour = smooth(0.02, 0.22, age - hurt) * (1 - 0.55 * down) * (1 - calm); body.limp = calm * (1 - 0.8 * prop); body.step(ms); const C = body.cars; let pushed = led > 0; for (let c = 0; c < C.n; c++) if (C.hit[c] > 0) pushed = true;
      // the road tears at clothes and skin, the more the faster he slides, and the last slow roll ends in a sigh
      if (down > 0.2 && body.still < 0.4 && !pushed) {
        const v = Math.hypot(vel[0], vel[2]) || 1e-6, k = Math.min(0.5, (Math.min(v * 6, (1.5 + 0.25 * v) * (1 + 1.2 * late)) * down + v * 3.5 * calm) * DT / v); body.turning(spin); const r = 3 * calm * DT;
        body.shove(-vel[0] * k, 0, -vel[2] * k, -spin[0] * r, -spin[1] * r, -spin[2] * r);
      }
      tired = pushed ? 0 : down === 1 && speed < 0.6 && lies ? Math.min(1, tired + DT / 0.7 * (1 - 0.85 * prop * (1 - late)) * (1 + late)) : Math.max(0, tired - DT / 0.3); body.tired = tired;
      // soft as he is, he does not go on rolling down the hill like a barrel
      if (tired > 0.2 && body.still < 0.4) { const k = 0.5 * tired * tired; body.turning(spin); body.shove(-vel[0] * k, -vel[1] * k, -vel[2] * k, -spin[0] * k, -spin[1] * k, -spin[2] * k); }
      if (led > 0) {                                           // on the way that was chosen, while the car still pushes
        // glass and roof may lift him more than that, and hold him up only a little
        const all = over1 ? SLID : LED, late = all - led; led -= DT; goal[1] -= G * DT; body.turning(spin); const k = late < LED ? 0.35 : 0.08, on = late < LED ? 1 : 0.5; let up = goal[1] - vel[1]; if (over1 && up < 0 && late > 0.03) { up = 0; goal[1] = vel[1]; }
        body.shove((goal[0] - vel[0]) * on, up, (goal[2] - vel[2]) * on, (goal[3] - spin[0]) * k, (goal[4] - spin[1]) * k, (goal[5] - spin[2]) * k);
        let touched = false; for (let c = 0; c < C.n; c++) if (C.id[c] === by && C.hit[c] > 0) touched = true; free = touched ? 0 : free + 1; if (free > (over1 ? 5 : 2) && late > (over1 ? 0.15 : 0.03)) led = 0; struck = -1;
        if (hold(had)) goal[1] = Math.min(goal[1], vel[1]); return;
      }
      for (let c = 0; c < C.n; c++) {
        const i = C.id[c]; if (C.hit[c] <= 0 && i !== struck) continue; if (i === by && age - last < AGAIN) continue;
        if (struck < 0 && C.hard[c] > 2) { struck = i; since = 0; hurt = age; const t = body.touches.find(t => t.on === 'car' && t.part < 13); hit = { car: i, hard: C.hard[c], x: t?.x ?? mid[0], y: t?.y ?? mid[1], z: t?.z ?? mid[2], way: 'free' }; }
        if (i === struck && ++since >= HONEST) { hit ??= { car: i, hard: C.hard[c], x: mid[0], y: mid[1], z: mid[2], way: 'free' }; throwOff(i, ms, c); struck = -1; }
        break;
      }
      // whatever stands firm throws him back: flesh alone would only drop down in front of it
      if (recoil > 0 && --recoil === 0 && struck < 0) {
        const x = vel[0] - came[0], z = vel[2] - came[2], l = Math.hypot(x, z); if (l > 2) { thrown = true; const k = Math.min(BACK, RECOIL[0] / l), y = Math.max(0, Math.min(UP * l, RECOIL[1]) - vel[1]), r = 1.1 + 0.8 * hash(8, seed); body.shove(x * k, y, z * k, z / l * r, 0.8 * (hash(9, seed) - 0.5), -x / l * r); }
      }
      if (!recoil && age - stopped > 0.5 && struck < 0) for (const t of body.touches) if (t.part < 13 && t.hard > 3.5 && (t.on === 'thing' || t.on === 'fence') && Math.abs(t.ny) < 0.7) { recoil = FELT; stopped = age; for (let c = 0; c < 3; c++) came[c] = before[c]; break; }
      hold(had);
      // and he is no spinning top
      body.turning(spin); const w = Math.hypot(spin[0], spin[1], spin[2]); if (w > LIMITS.spin * 1.15) { const k = (LIMITS.spin * 1.15 / w - 1) * 0.25; body.shove(0, 0, 0, spin[0] * k, spin[1] * k, spin[2] * k); }
    },
    pose: (f: number, o: Pose): Pose => body.pose(f, o),
    /** Leads him to where somebody else says he is, for riders of other clients: to be called every step with the place of his state (MIDDLE below his own) and its speed. A blow that he took over there,
     *  a jump in what is told, hits him here at once; the rest goes firmly in the first moments, while what was drawn of him had to be a guess, then gently, and harder again if he is far off. A car that hits him here
     *  as well throws him the way it has thrown him there. */
    lead(x: number, foot: number, z: number, vx: number, vy: number, vz: number): void {
      const under = body.floor(x, z), flies = foot - under > 0.03, y = flies ? foot + MIDDLE : under + 0.4, age = body.age; if (told && age < 0.7 && Math.hypot(vx - truth[3], vy - truth[4], vz - truth[5]) > 5) owed = 5; told = true; truth.set([x, y, z, vx, vy, vz]); if (body.still > 0.2) return;
      const high = age > 0 ? mid[1] - body.floor(mid[0], mid[2]) : 1, air = flies && age < 0.8 ? 1 : smooth(0.4, 0.8, high), ex = x - mid[0], ey = y - mid[1], ez = z - mid[2], ux = vx - vel[0], uy = (vy - vel[1]) * air, uz = vz - vel[2];
      if (owed && owed-- && ux * ux + uy * uy + uz * uz > 25) { const s = 2.4 / Math.hypot(ux, uz, 1); body.shove(ux * 0.6, uy * 0.6, uz * 0.6, uz * s, 0, -ux * s); return; }            // and it turns him over the way it sends him
      const most = lerp(GUIDE[0], GUIDE[1], smooth(0.3, 0.9, age)) + 8 * clamp(Math.sqrt(ex * ex + ez * ez) - 1, 0, 3), ax = ex * 30 + ux * 9, ay = ey * 30 * air + uy * 9, az = ez * 30 + uz * 9, l = Math.sqrt(ax * ax + ay * ay + az * az), k = l > most ? most / l * DT : DT;
      if (l > 0.5) body.shove(ax * k, ay * k, az * k);
    },
  };
}
