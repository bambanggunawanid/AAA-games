/** Cameras: low behind the rider, around him when he lies on the road or stands at the finish, and the shots of the title film.
 *  Roll follows the engine: positive raises the right edge of the picture, so banking with a right turn is negative. */
import { RiderFlags, type RiderNetState } from '../net/types.ts';
import type { CameraPose, Ground, RiderState, Track } from './types.ts';
import { MIDDLE } from './fall.ts';
import { createLens, type Passing } from './manners.ts';
import { gap, type Hazards } from './obstacles.ts';
import { TrackFlag } from './types.ts';
import { clamp, clamp01, ease, lerp, noise, smooth, wrap } from './math.ts';
import { asRoad, newSample, PARAPET, SHOULDER, type Road } from './track.ts';

const DEG = Math.PI / 180;

export interface ChaseOptions {
  fovScale: number;                            // Settings.fov, 1 = as designed
  shake: number;                               // 0..1
  reduced: boolean;                            // calm picture: no roll, no shake, steady field of view
  aspect?: number;                             // width of the picture / its height, 16 / 9 if nobody says
}
export interface ChaseCamera {
  readonly pose: CameraPose;
  /** The last update jumped (start, respawn): drop motion blur and temporal history for this frame. */
  readonly cut: boolean;
  update(dt: number, rider: RiderState, o: ChaseOptions): CameraPose;
  /** Somebody between the lens and the rider: do not draw him. */
  blocked(other: RiderNetState): boolean;
  /** The next update starts from scratch behind the rider. */
  reset(): void;
}

const newPose = (): CameraPose => ({ x: 0, y: 0, z: 0, tx: 0, ty: 0, tz: 1, roll: 0, fov: 50 * DEG, focus: 5, aperture: 0 });

/** Height of the ground a camera must stay above. */
function floorAt(track: Road, ground: Ground, x: number, z: number, at: { s: number; d: number }): number {
  track.projectTo(x, z, at.s, at);
  const bridge = (track.flagsAt(at.s) & TrackFlag.Bridge) !== 0, over = Math.abs(at.d) - track.halfWidth(at.s, at.d);
  return bridge && over < 2 ? track.surfaceY(at.s, at.d) : over < SHOULDER ? Math.max(track.surfaceY(at.s, at.d), bridge ? -1e9 : ground.height(x, z)) : ground.height(x, z);
}

/** Turns away from the wanted angle, tried when something solid stands in the picture of a fallen rider. */
const TURNS = [0, 0.3, -0.3, 0.6, -0.6, 0.9, -0.9, 1.25, -1.25, 1.6, -1.6, 2, -2, 2.5, -2.5, 3];
/** So far from him and so high above him the camera is that goes round him, m. */
const AWAY = 4.3, ABOVE = 1.35;
/** How bad it is if a car will come between them, where 0.5 is a bush and 1 something firm. */
const CAR = 0.3;
/** Seconds a camera needs to get to another place around him before a car is there. */
const TIME = 0.8;
/** Metres that it may be ahead of or behind somebody whom a car has stopped. */
const LAG = 0.7;
/** So far beside the middle of the picture he may be, rad: half way to its edge. In an upright window, whose edge is nearer, it is less. */
const MARGIN = 0.42;

/** `solid`: poles, trunks and rocks, so that none of them ends up between the lens and a fallen rider. `cars`: none of them drives through the lens, and if that can be helped none hides him. */
export function createChaseCamera(given: Track, ground: Ground, solid?: Hazards, cars?: Passing): ChaseCamera {
  const track = asRoad(given), road = newSample(), at = { s: 0, d: 0 }, pose = newPose(), lens = cars && createLens(track, cars);
  const q = {
    ready: false, cut: true, x: 0, y: 0, z: 0, yaw: 0, yawV: 0, look: 0, dist: 3, high: 1.4, tilt: 0, slope: 0, fov: 50, roll: 0, pace: 0, t: 0, floor: -1e9,
    down: 0, park: 0, orbit: 0, swing: 1, jolt: 0, crashed: false, turn: 0, turnTo: 0,
    vx: 0, vz: 0, fly: 0,                                      // how fast the point it hangs on goes, and how high above the road he flies
  };
  /** How much stands between him and a lens that looks down at him from there, 0 = nothing. Leaves count half, what the lens itself would be in counts most. */
  const cover = (yaw: number): number => {
    let n = 0; if (solid) for (let t = 0.6; t < AWAY + 0.4; t += 0.3) {
      const x = q.x - Math.sin(yaw) * t, z = q.z - Math.cos(yaw) * t, y = q.y + lerp(0.3, ABOVE, Math.min(1, t / AWAY)), here = t > AWAY - 0.6;
      if (solid.hit(x, y, z, here ? 0.65 : 0.3)) n += here ? 4 : 1; else if (solid.near(x, z).some(o => o.light === 'bush' && y < o.y + o.h && gap(o, x, z) < -0.1 * o.r)) n += 0.5;
    }
    return n;
  };

  function update(dt: number, r: RiderState, o: ChaseOptions): CameraPose {
    const v = r.speed, lying = r.crash !== null, home = (r.flags & RiderFlags.Finished) !== 0;
    const moved = Math.hypot(r.x - q.x, r.z - q.z);
    q.cut = !q.ready || moved > 1.5 + v * dt * 1.5 || (q.crashed && !lying);                  // farther than he can have ridden, or on his feet again
    // time constants of 0 snap
    const k = (tau: number) => (q.cut ? 1 : ease(dt, tau));
    q.ready = true; q.t += dt;

    // which way the rider goes, and where the road leads: the camera trails the first and looks toward the second
    track.at(r.s + 6 + v * 0.75, road);
    const ahead = Math.atan2(road.tx, road.tz), slope = clamp(road.grade, -0.25, 0.25);
    if (q.cut) { q.yaw = r.yaw; q.yawV = 0; q.down = 0; q.park = 0; q.jolt = 0; q.pace = v; }
    if (lying && (q.cut || !q.crashed)) {                      // goes round him on the side of the road, not into the cliff beside it
      q.jolt = q.cut || o.reduced ? 0 : o.shake; q.orbit = 0; q.swing = (r.d > 0 ? -1 : 1) * (Math.cos(ahead - q.yaw) < 0 ? -1 : 1);
    }
    if (lying && !q.crashed) q.turn = q.turnTo = 0;
    q.crashed = lying;
    if (!lying) {
      const w = 11, a = wrap(r.yaw - q.yaw);                   // critically damped, so the picture swings but never overshoots
      for (let left = Math.min(dt, 0.1); left > 1e-6; left -= 1 / 240) { const h = Math.min(left, 1 / 240), e = wrap(r.yaw - q.yaw); q.yawV += (w * w * e - 2 * w * q.yawV) * h; q.yaw += q.yawV * h; }
      if (Math.abs(a) > 1.4) { q.yaw = r.yaw - Math.sign(a) * 1.4; }
    }
    q.down += ((lying ? 1 : 0) - q.down) * k(0.4);
    q.park += ((home && v < 6 ? 1 : 0) - q.park) * k(1.3);
    const still = Math.max(q.down, q.park);
    q.orbit += dt * (0.2 * q.down * q.swing + 0.17 * q.park);
    if (lying) {
      const a = q.yaw + q.orbit, hides = (turn: number) => Math.max(cover(a + turn), cover(a + turn + 0.25 * q.swing));
      // a car that comes: over to where none is in the way, as long as there is time for it
      const soon = (turn: number) => lens?.trouble(r.t, r.s, q.x - Math.sin(a + turn) * AWAY, q.y + ABOVE, q.z - Math.cos(a + turn) * AWAY, q.x, q.y + 0.4, q.z) ?? Infinity, t = soon(q.turnTo);
      const bad = hides(q.turnTo); if (bad || t > TIME && t < Infinity) {
        // the nearest view from here that is clear and stays so, or else the one with the least in the way; but not from one bad view to another unless only half as much is in the way there
        let least = 0.5 * (bad + (t < Infinity ? CAR : 0)); for (const turn of [...TURNS].sort((u, v) => Math.abs(u - q.turn) - Math.abs(v - q.turn))) { let c = hides(turn); if (c < least && soon(turn) < Infinity) c += CAR; if (c >= least) continue; least = c; q.turnTo = turn; if (!c) break; }
      }
      q.turn += clamp((q.turnTo - q.turn) * k(0.3), -3.5 * dt, 3.5 * dt);
    } else q.turn -= q.turn * k(0.5);

    // body language: lower in a tuck and lower still when the glove is down
    const low = r.crouch * 0.26 + (r.flags & RiderFlags.HandDown ? 0.16 : 0), fast = smooth(5, 28, v);
    q.pace += (v - q.pace) * k(0.55);
    const surge = o.reduced ? 0 : clamp((v - q.pace) * 0.11, -0.4, 0.35);                              // falls back when he shoots off, closes in when he slides
    q.dist += (lerp(3, 2.62, fast) - 0.18 * r.crouch + surge - q.dist) * k(0.16);
    q.high += (1.4 - low - q.high) * k(0.22);
    q.tilt += ((-4.2 + low * 3) * DEG - q.tilt) * k(0.25);
    q.slope += (slope - q.slope) * k(0.35);
    q.look += (clamp(wrap(ahead - q.yaw) * 0.34, -0.27, 0.27) * (1 - still) - q.look) * k(0.3);
    q.fov += ((o.reduced ? 54 : lerp(50, 59, fast) + 1.5 * r.draft) - q.fov) * k(0.35);
    q.roll += (o.reduced ? 0 : -r.lean * (0.032 + 0.02 * r.slide) * smooth(3, 10, v) * (1 - still) - q.roll) * k(0.2);
    if (o.reduced) q.roll = 0;

    // the point everything is hung on: the rider, without the chatter of the wheels. A blow stops him at once, a camera needs a moment longer
    q.y += r.vy * dt; q.y += (r.y - q.y) * k(0.08);
    if (lying && !q.cut) {
      const f = k(0.09); q.vx += (r.vx - q.vx) * f; q.vz += (r.vz - q.vz) * f; q.x += q.vx * dt; q.z += q.vz * dt; const c = k(0.16), dx = r.x - q.x, dz = r.z - q.z, far = Math.hypot(dx, dz) * (1 - c), most = far > LAG ? c + (1 - c) * (1 - LAG / far) : c; q.x += dx * most; q.z += dz * most;
    } else { q.x = r.x; q.z = r.z; q.vx = r.vx; q.vz = r.vz; }
    // whoever flies is seen from below, with the road he flies over: the lens rises only a little with him, and goes back
    q.fly += ((lying ? Math.max(0, (r.crash!.high ?? 0) - MIDDLE) : 0) - q.fly) * k(0.12);

    const yaw = q.yaw + q.orbit * (still > 0.001 ? 1 : 0) + q.turn, dist = lerp(q.dist, AWAY + 0.38 * q.fly, still), high = lerp(q.high, lerp(ABOVE, 1.15, q.park), still) - 0.62 * q.fly;
    const fx = Math.sin(yaw), fz = Math.cos(yaw), aside = 0.2 * (1 - still) - 0.55 * q.park;              // he rides a little right of the middle
    let ex = q.x - fx * dist + fz * aside, ez = q.z - fz * dist - fx * aside, ey = q.y - q.slope * dist * (1 - still) + high;
    if (lens) { const by = lens.aside(r.t, q.cut ? 9 : dt, r, ex, ey, ez); ex += by.x; ez += by.z; }
    // on the bridge the lens stays between the walls, as he does: from outside or from within the stone nothing of him would be seen
    if (lying) { at.s = r.s; track.projectTo(ex, ez, r.s, at); if (track.flagsAt(at.s) & TrackFlag.Bridge) { const over = Math.abs(at.d) - track.halfWidth(at.s, at.d) - PARAPET + 0.35, far = Math.abs(r.d) - track.halfWidth(r.s, r.d) - PARAPET; if (over > 0 && far < 0) { track.at(at.s, road); const l = over * Math.sign(at.d) / Math.hypot(road.tx, road.tz); ex += road.tz * l; ez -= road.tx * l; } } }
    at.s = r.s;
    const floor = floorAt(track, ground, ex, ez, at) + 0.38;
    q.floor = q.cut || floor > q.floor ? floor : q.floor + (floor - q.floor) * k(0.25);
    ey = Math.max(ey, q.floor);

    // where to: along the road during the ride, at the body or the person when it is over
    const lx = Math.sin(q.yaw + q.look), lz = Math.cos(q.yaw + q.look), up = Math.tan(Math.atan(q.slope) + q.tilt);
    const bx = q.x - fz * 0.1 - ex + fz * 0.55 * q.park, by = q.y + lerp(0.45, 0.95, q.park) + 0.12 * q.fly - ey, bz = q.z - ez - fx * 0.55 * q.park, bl = 12 / Math.hypot(bx, by, bz);
    let tx = lerp(lx * 12, bx * bl, still), ty = lerp(up * 12, by * bl, still), tz = lerp(lz * 12, bz * bl, still);

    // beside a car the lens goes far aside. He does not leave the picture for that: the view turns with him, in an upright picture with himself and not with the point that follows him
    { const own = lying && !q.cut && (o.aspect ?? 16 / 9) < 1, off = wrap(Math.atan2((own ? r.x : q.x) - ex, (own ? r.z : q.z) - ez) - Math.atan2(tx, tz)), m = Math.abs(off) - Math.min(MARGIN, 0.55 * Math.atan(Math.tan(pose.fov / 2) * (o.aspect ?? 16 / 9))), over = m <= -0.12 ? 0 : m >= 0.12 ? m : (m + 0.12) ** 2 / 0.48; if (over) { const c = Math.cos(over), n = Math.sin(over) * Math.sign(off), x = tx; tx = x * c + tz * n; tz = tz * c - x * n; } }

    // hands holding the camera: speed, broken ground, wobble, and the blow of a crash
    let roll = q.roll;
    if (!o.reduced && o.shake > 0) {
      const rough = r.surface === 'gravel' ? 1 : r.surface === 'grass' ? 1.3 : 0, m = o.shake * (1 - q.down) * (0.32 * smooth(10, 30, v) + (rough + 0.5 * r.wobble) * smooth(2, 14, v)), j = q.jolt;
      const a = noise(q.t * 11.3, 21), b = noise(q.t * 9.1, 22), c = noise(q.t * 7.7, 23);
      const swing = 0.075 * m + 0.5 * j;
      tx += lz * -a * swing; tz -= lx * -a * swing; ty += b * swing + 0.05 * o.shake * r.bump * (1 - still);
      ey += (0.009 * m + 0.05 * j) * c - 0.018 * o.shake * r.bump * (1 - still); ex += fz * a * (0.006 * m + 0.05 * j); ez -= fx * a * (0.006 * m + 0.05 * j);
      roll += (0.004 * m + 0.05 * j) * c;
      q.jolt *= 1 - ease(dt, 0.22);
    }
    pose.x = ex; pose.y = ey; pose.z = ez; pose.tx = ex + tx; pose.ty = ey + ty; pose.tz = ez + tz; pose.roll = roll;
    pose.fov = clamp(lerp(q.fov, 42, q.park) * o.fovScale, 25, 95) * DEG;
    pose.focus = lerp(12, Math.hypot(q.x - ex, q.y + 0.9 - ey, q.z - ez), still); pose.aperture = q.park < 0.01 ? 0 : 0.55 * q.park;
    return pose;
  }
  return {
    pose, update, get cut() { return q.cut; }, reset() { q.ready = false; },
    blocked(p) {
      const dx = q.x - pose.x, dz = q.z - pose.z, l = Math.hypot(dx, dz) || 1, px = p.x - pose.x, pz = p.z - pose.z, along = (px * dx + pz * dz) / l;
      return along > -0.8 && along < Math.min(1.9, l - 0.6) && Math.abs(px * dz - pz * dx) / l < 0.62 + 0.25 * Math.max(0, along);
    },
  };
}

/* ---------- title film ---------- */

/** As world.json has them: a place to stand, something to look at, and the metre of road it belongs to. */
export interface WorldShot { name: string; x: number; y: number; z: number; tx: number; ty: number; tz: number; s: number }

export interface TitleShot {
  name: string; seconds: number;
  /** Where on the road the rider to follow should be when the shot begins. */
  s: number;
  /** Camera `t` seconds into the shot. Depends on nothing but t and the rider, so it can be paused and scrubbed. */
  pose(t: number, rider: RiderNetState, out?: CameraPose): CameraPose;
}

const pace = 21;                               // m/s, about what a rider does between bends
/** Metres between the riders of the filmed pack and the one the camera is with, from the front to the back; the quicker ones ride in front, so they never bunch up. */
export const PACK = [21, 9.5, 0, -8, -19] as const;
/** How far a shot chosen for its view turns after a rider `off` radians from the middle: it glances at him, but keeps the view. */
const glance = (off: number, t: number) => 0.35 * smooth(0, 2.5, t) * smooth(1.27, 0.72, off);
/** Slow start, slow end. */
const glide = (t: number, seconds: number) => { const u = clamp01(t / seconds); return u + 0.25 * (u * u * (3 - 2 * u) - u); };

export function titleShots(given: Track, shots?: readonly WorldShot[] | null, ground?: Ground): TitleShot[] {
  const track = asRoad(given), road = newSample(), at = { s: 0, d: 0 }, L = track.length, out: TitleShot[] = [];
  const above = (x: number, y: number, z: number, s: number, clear: number) => { at.s = s; return ground ? Math.max(y, floorAt(track, ground, x, z, at) + clear) : y; };
  const set = (o: CameraPose, x: number, y: number, z: number, tx: number, ty: number, tz: number, fov: number, aperture: number, sharp: number, roll = 0) => {
    o.x = x; o.y = y; o.z = z; o.tx = tx; o.ty = ty; o.tz = tz; o.fov = fov * DEG; o.aperture = aperture; o.focus = Math.max(0.5, sharp); o.roll = roll; return o;
  };

  /** Travels with the rider: metres ahead of him, to his right and above the road, from the first to the last picture. */
  const along = (name: string, s: number, seconds: number, from: [number, number, number], to: [number, number, number], aim: number, fov: number, aperture: number): void => {
    out.push({
      name, s, seconds,
      pose(t, r, o = newPose()) {
        const u = glide(t, seconds); track.at(r.s, road);
        const l = 1 / Math.hypot(road.tx, road.tz), fx = road.tx * l, fz = road.tz * l, a = lerp(from[0], to[0], u), b = lerp(from[1], to[1], u), h = lerp(from[2], to[2], u);
        const x = r.x + fx * a - fz * b, z = r.z + fz * a + fx * b, y = above(x, r.y + road.grade * a + h + 0.012 * noise(t * 2.1, 31), z, r.s + a, 0.2);
        const lx = r.x + fx * 0.15, ly = r.y + aim, lz = r.z + fz * 0.15;
        return set(o, x, y, z, lx, ly, lz, fov, aperture, Math.hypot(lx - x, ly - y, lz - z), 0.012 * noise(t * 0.7, 33));
      },
    });
  };
  /** Stands beside the road at metre `s` and turns with the rider, sliding slowly along its rail; the lens zooms so that he fills about `size` of the height. */
  const stand = (name: string, s: number, side: number, off: number, h: number, before: number, seconds: number, size: number, aperture: number): void => {
    track.at(s, road);
    const l = 1 / Math.hypot(road.tx, road.tz), fx = road.tx * l, fz = road.tz * l, d = side * ((side < 0 ? road.hwl : road.hwr) + off);
    const x0 = road.x - fz * d, z0 = road.z + fx * d, y0 = track.surfaceY(s, d);
    out.push({
      name, s: Math.max(0, s - before), seconds,
      pose(t, r, o = newPose()) {
        const u = glide(t, seconds) - 0.5, x = x0 + fx * u * 1.6, z = z0 + fz * u * 1.6, y = above(x, y0 + h + 0.25 * u, z, s, Math.min(h, 0.4));
        const far = Math.hypot(r.x - x, r.z - z), lead = 0.06 * smooth(4, 14, far), lx = r.x + r.vx * lead, ly = r.y + 0.85, lz = r.z + r.vz * lead;
        const fov = clamp(2 * Math.atan(0.9 / (Math.max(far, 1) * lerp(size * 0.75, size * 1.15, u + 0.5))) / DEG, 11, 46);
        return set(o, x, y, z, lx, ly, lz, fov, aperture, Math.hypot(lx - x, ly - y, lz - z));
      },
    });
  };
  /** High up beside the road, moving along with him at half his pace. */
  const wide = (name: string, s: number, side: number, off: number, h: number, seconds: number, fov: number): void => {
    track.at(s + pace * seconds * 0.5, road);
    const l = 1 / Math.hypot(road.tx, road.tz), fx = road.tx * l, fz = road.tz * l, cx = road.x - fz * side * off, cz = road.z + fx * side * off; let cy = road.y + h;
    // climbs until nothing stands between the camera and the road
    if (ground) for (const p of [0, 0.25, 0.5, 0.75, 1]) {
      const e = track.at(s + pace * seconds * p), px = cx + fx * (p - 0.5) * 40, pz = cz + fz * (p - 0.5) * 40;
      for (const w of [0.02, 0.1, 0.25, 0.45, 0.65]) { const g = ground.height(lerp(px, e.x, w), lerp(pz, e.z, w)) + 3; cy = Math.max(cy, (g - w * (e.y + 1)) / (1 - w)); }
    }
    out.push({
      name, s, seconds,
      pose(t, r, o = newPose()) {
        const u = glide(t, seconds) - 0.5, x = cx + fx * u * 40, z = cz + fz * u * 40, y = above(x, cy - u * h * 0.25, z, s, 3), lx = r.x + r.vx * 0.5, ly = r.y + 1, lz = r.z + r.vz * 0.5;
        return set(o, x, y, z, lx, ly, lz, fov, 0, Math.hypot(lx - x, ly - y, lz - z));
      },
    });
  };

  // find places worth filming in whatever road there is
  const has = (s: number, f: number) => (track.flagsAt(s) & f) !== 0, run = (f: number, length: number, from = track.start + 120) => {
    let best = -1, quality = -1;
    for (let s = from; s < track.finish - length - 60; s += 10) {
      let q = 0; for (let p = 0; p < length; p += 10) q += (has(s + p, f) ? 1 : 0) - Math.abs(track.kappaAt(s + p)) * 25;
      if (q > quality) { quality = q; best = s; }
    }
    return best;
  };
  const seaLeft = run(TrackFlag.SeaLeft, 130), seaRight = run(TrackFlag.SeaRight, 130), sea = seaLeft >= 0 ? seaLeft : seaRight >= 0 ? seaRight : track.start + 500;
  const seaSide = sea >= 0 && has(sea + 60, TrackFlag.SeaLeft) ? -1 : 1;
  let hairpin = -1, tightest = 0, second = -1, secondK = 0;
  for (let s = track.start + 150; s < track.finish - 100; s += 4) { const k = Math.abs(track.kappaAt(s)); if (k > tightest) { tightest = k; hairpin = s; } }
  for (let s = track.start + 150; s < track.finish - 100; s += 4) { const k = Math.abs(track.kappaAt(s)); if (k > secondK && Math.abs(s - hairpin) > 160) { secondK = k; second = s; } }
  const outside = (s: number) => (track.kappaAt(s) > 0 ? -1 : 1), bridge = track.data.bridge;

  along('beside the board', sea, 6, [-1.6, -seaSide * 2.3, 0.36], [2.5, -seaSide * 2.05, 0.46], 0.78, 47, 0.7);
  stand('hairpin', hairpin, outside(hairpin), 1.1, 0.5, 44, 6, 0.46, 0.45);
  along('behind the wheels', Math.max(track.start + 60, second - 70), 5.5, [-3.6, 0.5, 0.3], [-2.6, -0.5, 0.95], 0.8, 50, 0.45);
  wide('from above', clamp(sea + 160, 0, L - 260), seaSide, 46, 24, 7, 25);
  if (bridge.s1 > bridge.s0) along('over the bridge', Math.max(0, bridge.s0 - 20), 7, [-9, 1.2, 3.8], [-6.5, 0.2, 1.7], 1.1, 44, 0);
  along('ahead of him', clamp(track.start + 560, 0, L - 200), 5.5, [5.2, 0.7, 0.55], [3.4, -0.8, 0.8], 0.85, 40, 0.65);
  stand('last bend', second, outside(second), 1.6, 0.7, 50, 6, 0.4, 0.35);

  /** Where the rider has to be when a shot begins, so that he and the pack around him are in the picture, in the open and near for as long as possible.
   *  Null: the road is never in view for long enough. */
  const cue = (p: WorldShot, seconds: number): number | null => {
    const vx = p.tx - p.x, vy = p.ty - p.y, vz = p.tz - p.z, vl = Math.hypot(vx, vy, vz) || 1, cell = 5, dt = 0.25;
    const s0 = Math.max(0, p.s - 200), n = Math.max(2, Math.ceil((Math.min(L, p.s + 100 + 22 * seconds) - s0) / cell));
    const open = new Uint8Array(n), off = new Float64Array(n), near = new Float64Array(n), speed = new Float64Array(n);
    for (let j = 0; j < n; j++) {                              // what each piece of road looks like from there
      const s = s0 + j * cell; track.at(s, road);
      speed[j] = Math.min(clamp(Math.sqrt(7.5 / Math.max(1e-4, Math.abs(road.kappa))), 9, 22), Math.sqrt(2.4 * Math.max(4, s - track.start)));   // they push off from standing
      const x = road.x - road.tz * 1.7, y = road.y + 1, z = road.z + road.tx * 1.7, dx = x - p.x, dy = y - p.y, dz = z - p.z, l = Math.hypot(dx, dy, dz) || 1;
      off[j] = Math.acos(clamp((dx * vx + dy * vy + dz * vz) / (l * vl), -1, 1)); near[j] = lerp(0.25, 1, smooth(160, 25, l)); open[j] = l > 4 ? 1 : 0;
      if (open[j] && off[j] < 0.86 && ground) for (let i = 1, m = Math.min(32, Math.ceil(l / 2.5)); i < m; i++) if (ground.height(lerp(p.x, x, i / m), lerp(p.z, z, i / m)) > lerp(p.y, y, i / m) - 0.2) { open[j] = 0; break; }
    }
    const cellAt = (s: number) => clamp(Math.round((s - s0) / cell), 0, n - 1);
    const look = (j: number, t: number) => open[j] * smooth(0.6, 0.42, off[j] * (1 - glance(off[j], t)));
    let best: number | null = null, most = 0;
    for (let from = Math.max(0, p.s - 170); from <= Math.min(L - 160, p.s + 60); from += 10) {
      let s = from, sum = 0, clear = 0;
      for (let t = 0; t < seconds; t += dt) {
        const j = cellAt(s), star = look(j, t); let any = 0; for (const ahead of PACK) { const k = cellAt(s + ahead); any = Math.max(any, look(k, t) * near[k]); }
        clear += star * dt; sum += (star * near[j] + any) * (1 + 0.2 * t / seconds) * dt;                                                // rather arriving than leaving
        s += speed[j] * dt;
      }
      if (clear > 1.2 && sum > most) { most = sum; best = from; }
    }
    return best;
  };
  // shots chosen by hand in the world come in between
  (shots ?? []).filter(p => [p.x, p.y, p.z, p.tx, p.ty, p.tz, p.s].every(Number.isFinite)).forEach((p, i) => {
    const seconds = 6.5, start = cue(p, seconds), dx = p.tx - p.x, dz = p.tz - p.z, l = Math.hypot(dx, dz) || 1, reach = clamp(l * 0.03, 0.6, 5), sx = -dz / l * reach, sz = dx / l * reach;
    if (start === null) return;
    const shot: TitleShot = {
      name: p.name, seconds, s: start,
      pose(t, r, o = newPose()) {
        const u = glide(t, seconds) - 0.5, x = p.x + sx * u * 2, z = p.z + sz * u * 2, y = above(x, p.y + 0.15 * reach * u, z, p.s, 0.4);
        const rx = r.x - x, ry = r.y + 1 - y, rz = r.z - z, rl = Math.hypot(rx, ry, rz) || 1, wx = p.tx - x, wy = p.ty - y, wz = p.tz - z, wl = Math.hypot(wx, wy, wz) || 1;
        const facing = glance(Math.acos(clamp((rx * wx + ry * wy + rz * wz) / (rl * wl), -1, 1)), t);
        return set(o, x, y, z, x + lerp(wx / wl, rx / rl, facing) * 20, y + lerp(wy / wl, ry / rl, facing) * 20, z + lerp(wz / wl, rz / rl, facing) * 20, 42, 0, rl);
      },
    };
    out.splice(Math.min(out.length, 2 * i + 1), 0, shot);
  });
  return out;
}
