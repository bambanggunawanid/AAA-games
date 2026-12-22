/** The local rider: a point on wheels with a posture, a lean and a board that can be thrown sideways.
 *  World space, fixed steps of 1/120 s, no allocation except when something happens.
 *  Signs: lean, steer, d and the slide angle are positive to the right; yaw grows to the LEFT (rotation about +Y). */
import type { Surface } from '../audio/types.ts';
import { RiderFlags } from '../net/types.ts';
import type { Controls, CrashCause, GameEvent, Ground, RiderState } from './types.ts';
import { TrackFlag } from './types.ts';
import { clamp, clamp01, hash, lerp, noise, smooth, TAU, wrap } from './math.ts';
import type { Hazards, Solid } from './obstacles.ts';
import { BLEND, SHOULDER, SHOULDER_FALL, newSample, type Road } from './track.ts';
import { DT, G, T } from './tuning.ts';

const RAD = Math.PI / 180, KICK = T.kickAngle * RAD;
const enum Slide { None, Kick, Hold, Release }
const PUSH_ON = 0.22, PUSH_OFF = 0.58;                        // the part of a stride in which the foot drives
const BODY = 0.3;                                             // radius of the rider for posts, rails and cars
const PASS = 12;                                              // a jump along the road this long within one step means another pass of it
/** Metres from the asphalt edge to the face of the guard rails, there and where they close up to the bridge, and to the kerb of the bridge. The world is built to the same numbers. */
const RAIL = 1.1, RAIL_AT_BRIDGE = 0.5, PARAPET = 0.9;
const k = (tau: number) => 1 - Math.exp(-DT / tau);
const K_DOWN = k(0.15), K_UP = k(0.1), K_ARMS = k(0.12), K_NORMAL = k(0.05), K_DRAFT = k(0.2);

export interface RiderHooks {
  emit(e: GameEvent): void;
  /** `angle` is the widest the board stood, rad. */
  slideEnd(metres: number, angle: number, clean: boolean): void;
  air(seconds: number): void;
}

export const blankRider = (): RiderState => ({
  t: 0, x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0, yaw: 0, board: 0, lean: 0, crouch: 0, slide: 0, steer: 0, s: 0, flags: 0, score: 0,
  speed: 0, d: 0, nx: 0, ny: 1, nz: 0, grounded: true, surface: 'asphalt', hand: 0, handX: 0, handY: 0, handZ: 0,
  push: -1, brake: 0, bump: 0, draft: 0, wobble: 0, crash: null,
});

export type Rider = ReturnType<typeof createRider>;

export function createRider(track: Road, ground: Ground, hazards: Hazards, assist: number, hooks: RiderHooks) {
  const st = blankRider(), road = newSample(), at = { s: 0, d: 0 };
  // everything that lives between steps and is nobody else's business
  const q = {
    x: 0, y: 0, z: 0, vy: 0, yaw: 0, v: 0, s: 0, d: 0,
    lean: 0, leanV: 0, crouch: 0, arms: 0, draft: 0, wob: 0, wobT: 0, bump: 0, bumpV: 0, nx: 0, ny: 1, nz: 0,
    stride: -1, pushes: 0,
    phase: Slide.None as Slide, ang: 0, angV: 0, dir: 1, slideT: 0, mix: 0, kick: 0, held: false, fromHold: false, metres: 0, widest: 0, dirty: false,
    air: 0, up: false, airWait: 0, off: 0, idle: 0, markX: 0, markZ: 0, markT: 0, safe: 0, wildT: 0, railT: 0,
    bend: 0, tooFast: false, outTuck: false,                  // how the asphalt was left, for the words after a crash
    tx: 0, tz: 0, spin: 0, asked: false, what: '',            // tumbling, and after hitting what
    auto: false, halt: false, stopS: 0, stopD: 0,             // rolling to his place after the finish, braking for it
    outside: false,                                           // came along behind a guard rail, seen from the road
    goodT: 0, good: 0, fresh: false,                          // fresh: put back on the road during this very step
  };
  const goodS = new Float64Array(64), goodD = new Float64Array(64);
  const coast: Controls = { steer: 0, tuck: false, brake: true, slide: false };

  const deck = track.data.bridge, spans = deck.s1 > deck.s0;
  /** Metres beyond the asphalt at which rail or parapet stands at s. */
  const fenceAt = (s: number, bridge: boolean) => (bridge ? PARAPET : spans ? lerp(RAIL_AT_BRIDGE, RAIL, smooth(0, 9, Math.max(deck.s0 - s, s - deck.s1))) : RAIL);

  /** Height of whatever is under (x, z). Beyond the shoulder the land already meets the road; the short ease hides what little is left. */
  function heightAt(x: number, z: number, s: number, d: number, bridge: boolean): number {
    const over = Math.abs(d) - track.halfWidth(s, d);
    if (over <= (bridge ? PARAPET + 0.5 : SHOULDER)) return track.surfaceY(s, d);
    if (bridge) return ground.height(x, z);
    const land = ground.height(x, z), ease = smooth(SHOULDER, SHOULDER + 1, over);
    return ease === 1 ? land : lerp(track.surfaceY(s, d), land, ease);
  }

  function slideDirection(steer: number): number {
    if (Math.abs(steer) > 0.2) return Math.sign(steer);
    for (let i = 0; i < 10; i++) { const bend = track.kappaAt(q.s + q.v * 0.28 * i); if (Math.abs(bend) > 1 / 170) return Math.sign(bend); }    // the next bend within 2.5 s
    return Math.abs(q.lean) > 0.08 ? Math.sign(q.lean) : q.d > 1.4 ? -1 : 1;
  }

  function endSlide(): void {
    if (q.metres > 0) hooks.slideEnd(q.metres, q.widest, !q.dirty && q.wob < 0.5);
    q.metres = 0; q.widest = 0; q.dirty = false;
  }

  function slideStep(c: Controls): void {
    const press = c.slide && !q.held;
    q.held = c.slide; q.slideT += DT;
    if (press && (q.phase === Slide.None || q.phase === Slide.Release) && q.v > T.slideFrom && !q.up) {
      const dir = slideDirection(c.steer);
      if (dir !== q.dir && q.phase === Slide.Release) endSlide();            // a flick to the other side is a new slide
      q.dir = dir; q.phase = Slide.Kick; q.slideT = 0; q.fromHold = false; q.stride = -1; q.pushes = 0;
    }
    if (q.phase === Slide.Kick) {
      if (!c.slide && q.slideT >= T.kickMin) q.phase = Slide.Release;
      else if (c.slide && q.slideT >= T.holdAt) { q.phase = Slide.Hold; q.fromHold = true; glove(); }
    } else if (q.phase === Slide.Hold && (!c.slide || q.v < 2.5 || q.up)) {
      // letting go with the board far across at speed: the wheels bite and shake the rider
      const over = smooth(66, 80, Math.abs(q.ang) / RAD) * smooth(14, 24, q.v);
      if (over > 0) { q.wob = Math.min(0.95, q.wob + 0.75 * over); if (over > 0.4) q.dirty = true; }
      q.phase = Slide.Release;
    }
    const inward = clamp(q.lean * q.dir, -1, 1);
    const goal = q.phase === Slide.Kick ? KICK : q.phase === Slide.Hold ? (inward > 0 ? lerp(T.holdOut, T.holdIn, Math.min(1, inward * 1.25)) : lerp(T.holdOut, 64, -inward)) * RAD : 0;
    const w = q.phase === Slide.Kick ? 36 : q.phase === Slide.Hold ? 11 : q.fromHold ? 15.5 : 19;
    q.angV += (w * w * (goal * q.dir - q.ang) - 2 * w * q.angV) * DT; q.ang += q.angV * DT;
    q.mix = q.phase === Slide.Hold ? Math.min(1, q.mix + DT / 0.14) : Math.max(0, q.mix - DT / T.regrip);
    if (q.phase !== Slide.None) {
      q.metres += q.v * DT; q.widest = Math.max(q.widest, Math.abs(q.ang));
      if (q.phase === Slide.Release && Math.abs(q.ang) < 4 * RAD && q.mix === 0) { q.phase = Slide.None; endSlide(); }
    }
  }

  function glove(): void {
    hand();
    hooks.emit({ type: 'glove', x: st.handX, y: st.handY, z: st.handZ });
  }
  /** The glove touches down on the inside of the turn, behind the rider on the heel side (left), beside him on the toe side. */
  function hand(): void {
    const fx = Math.sin(q.yaw), fz = Math.cos(q.yaw), side = 0.78 * q.dir, along = q.dir < 0 ? -0.22 : 0.04;
    const dx = -fz * side + fx * along, dz = fx * side + fz * along;
    st.handX = q.x + dx; st.handZ = q.z + dz; st.handY = q.y - (q.nx * dx + q.nz * dz) / q.ny;
  }

  function step(input: Controls, shelter: number): void {
    q.fresh = false;
    if (q.safe > 0) q.safe -= DT;
    if (st.crash) { tumble(); return; }
    track.at(q.s, road);
    const bridge = (road.flags & TrackFlag.Bridge) !== 0, hw = q.d < 0 ? road.hwl : road.hwr, over = Math.abs(q.d) - hw;
    const surface: Surface = bridge ? 'concrete' : over <= 0 ? 'asphalt' : over <= SHOULDER ? 'gravel' : 'grass';
    const paved = bridge || over <= 0;
    const e = wrap(Math.atan2(road.tx, road.tz) - q.yaw), ce = Math.cos(e), se = Math.sin(e);     // e > 0: pointing right of the road
    const c = q.auto ? park(e) : input;

    // posture
    const tuck = c.tuck && !c.brake && q.stride < 0 && q.v > T.pushBelow - 0.5;
    const low = q.phase === Slide.Hold ? 0.6 : q.phase === Slide.Kick ? 0.35 : tuck ? 1 : 0;
    q.crouch += (low - q.crouch) * (low > q.crouch ? K_DOWN : K_UP);
    q.arms += ((c.brake && q.phase === Slide.None ? 1 : 0) - q.arms) * K_ARMS;
    q.draft += (shelter - q.draft) * K_DRAFT;

    // pushing off
    let drive = 0;
    if (c.brake) { q.pushes = 0; q.stride = -1; }
    if (q.stride < 0 && !q.up && q.phase === Slide.None && ((q.pushes > 0 && q.v < 8.5) || (c.tuck && !c.brake && q.v < T.pushBelow))) {
      q.stride = 0; if (q.pushes > 0) q.pushes--;
    }
    if (q.stride >= 0) {
      const was = q.stride; q.stride += DT / T.pushTime;
      if (was < PUSH_ON && q.stride >= PUSH_ON) hooks.emit({ type: 'push' });
      if (q.stride > PUSH_ON && q.stride <= PUSH_OFF) drive = T.pushGain / (T.pushTime * (PUSH_OFF - PUSH_ON));
      if (q.stride >= 1) q.stride = -1;
    }

    slideStep(c);

    // steering: input, a little help, then a lean that is quick at walking pace and heavy at speed
    let want = clamp(c.steer, -1, 1);
    const idle = 1 - smooth(0.04, 0.4, Math.abs(want));
    if (assist > 0 && idle > 0 && Math.abs(e) < 0.8 && q.phase === Slide.None) {
      const lane = clamp(q.d, 0.7, hw - 0.9), goal = Math.atan((lane - q.d) / Math.max(10, q.v * 1.1));
      want += clamp((goal - e) * q.v * 0.5, -1, 1) * T.assistLean * assist * idle;
    }
    const w = lerp(T.leanQuick, T.leanHeavy, clamp01((q.v - 10) / 18)) * (q.stride >= 0 ? 0.7 : 1);
    q.leanV += (w * w * (want - q.lean) - 2 * w * q.leanV) * DT; q.lean += q.leanV * DT;

    // sideways: what the lean asks for against what the wheels hold
    // one wheel after the other crosses the edge, so grip changes over half a metre
    const mu0 = bridge ? T.gripRoad : lerp(lerp(T.gripRoad, T.gripGravel, smooth(-0.1, 0.5, over)), T.gripGrass, smooth(SHOULDER - 0.3, SHOULDER + 0.3, over));
    const tucked = q.phase === Slide.None ? q.crouch : 0, a = Math.abs(q.ang);
    const thrown = q.phase === Slide.Kick || (q.phase === Slide.Release && !q.fromHold);                // a knock turns the board too, but throws nobody into the bend
    q.kick = Math.max(thrown ? clamp01(a / KICK) : 0, q.kick - DT / 0.14);
    const kick = q.kick;
    const mu = mu0 * (1 - (1 - T.gripTuck / T.gripRoad) * tucked) * (1 - 0.3 * q.wob) * (1 + T.kickGain * kick);
    const full = Math.min(q.v * q.v / T.minRadius, T.overAsk * T.gripRoad * G);
    const ask = full * (q.lean * (1 + T.kickGain * kick) + q.dir * kick * 0.45 * (1 - Math.min(1, Math.abs(q.lean))));
    const cap = q.up ? 1e-3 : G * (mu + (paved ? Math.sign(ask) * Math.tan(road.bank) : 0));
    const x = Math.abs(ask) / cap, held = Math.sign(ask) * cap * hold(x);
    const inward = clamp(q.lean * q.dir, -1, 1);
    const swept = q.dir * G * (mu0 / T.gripRoad) * (0.1 + (inward > 0 ? T.slideTurn - 0.1 : T.slideCounter) * inward);
    const lat = q.up ? 0 : lerp(held, swept, q.mix), beyond = q.up ? 0 : smooth(0.95, 1.5, x) * (1 - q.mix);

    // along the travel direction
    let rise: number;                                          // height gained per level metre ahead
    if (over <= SHOULDER || bridge) rise = ce * road.grade / Math.sqrt(1 - road.grade * road.grade) - se * (Math.tan(road.bank) + (paved ? 0 : Math.sign(q.d) * SHOULDER_FALL));
    else {
      const fx = Math.sin(q.yaw), fz = Math.cos(q.yaw);
      rise = clamp(ground.height(q.x + fx, q.z + fz) - ground.height(q.x - fx, q.z - fz), -1.4, 1.4) / 2;
    }
    const flat = 1 / Math.sqrt(1 + rise * rise);
    const cda = lerp(lerp(T.cdaStand, T.cdaTuck, q.crouch), T.cdaWide, q.arms) * (1 - T.draftCut * q.draft);
    let acc = (-T.slope * G * rise * flat - T.roll * G - T.halfRho * cda / T.mass * q.v * q.v) / T.inertia + drive - T.scrub * beyond;
    if (a > 0.03) acc -= G * (paved ? 1 : 0.6) * (slideBrake(a) + T.kickBite * kick * lerp(0.6, 1.3, clamp01((q.v - 8) / 20)));
    if (surface === 'gravel') acc -= 0.6 + 0.1 * q.v; else if (surface === 'grass') acc -= 0.7 + 0.22 * q.v;
    if (c.brake && q.v < 9 && !q.auto) acc -= 2.6 * smooth(9, 5, q.v);                            // shoe on the road
    if (q.halt) { const left = q.stopS - q.s; acc = Math.min(acc, left < 0.4 ? -1.6 : -q.v * q.v / (2 * left)); }
    q.v += q.up ? 0 : acc * DT;
    if (q.v < 0.25 && acc < 0) q.v = 0;
    // nearly standing: a foot turns the board down the road, or back to it
    if (q.v < 2.5 && !q.auto) q.yaw += clamp(e + (over > 0 ? Math.sign(q.d) * 0.7 : 0), -1, 1) * 1.8 * (1 - q.v / 2.5) * DT;

    // move
    const shake = q.wob * (paved ? 0.35 : 0.6) * Math.sin(q.wobT);
    const turn = q.v > 0.3 ? lat / q.v + shake * 0.25 : 0, mid = q.yaw - turn * DT / 2, run = q.v * flat * DT;
    q.yaw -= turn * DT; q.x += Math.sin(mid) * run; q.z += Math.cos(mid) * run;
    track.projectTo(q.x, q.z, q.s + run * ce, at);
    if (Math.abs(at.s - q.s) > PASS && !q.auto) { respawn(); return; }           // rolled down onto another pass of the road: no short cuts
    const joint = bridge !== ((track.flagsAt(at.s) & TrackFlag.Bridge) !== 0), cell = Math.floor(at.s);
    const crack = joint ? 1 : cell !== Math.floor(q.s) && paved && hash(cell, 11) < 1 / 60 ? 0.25 + 0.6 * hash(cell, 12) : 0;
    q.s = at.s; q.d = at.d;
    if (!q.auto && q.s > track.finish && q.s > track.length - 12) q.v = Math.min(q.v, 0.5);

    vertical(rise * flat * q.v, bridge, over, crack, surface);
    trouble(surface, paved, over, beyond, bridge);
    if (st.crash || q.fresh) return;
    if (paved && over < -0.5 && Math.abs(e) < 0.35 && !q.up && (q.goodT += DT) > 0.2) {
      q.goodT = 0; q.tooFast = false; q.good++; goodS[q.good & 63] = q.s; goodD[q.good & 63] = q.d;
    }
    publish(surface, beyond, c);
  }

  /** The board on the ground or just above it, and what the legs make of the road. */
  function vertical(climb: number, bridge: boolean, over: number, crack: number, surface: Surface): void {
    const y = heightAt(q.x, q.z, q.s, q.d, bridge), crest = track.crestAt(q.s) * q.v * q.v;
    q.airWait -= DT;
    if (q.up) {
      q.air += DT; q.vy -= T.airGravity * DT; q.y += q.vy * DT;
      if (q.y <= y) {
        const hit = clamp01((climb - q.vy) / 2.2);
        q.up = false; q.y = y; q.airWait = 1.2; q.bumpV += 16 * hit; q.wob = Math.min(0.9, q.wob + 0.2 * hit * (1 - q.crouch));
        if (q.air > 0.12) { hooks.emit({ type: 'bump', strength: 0.35 + 0.65 * hit }); hooks.air(q.air); }
      }
    } else {
      q.y = y; q.vy = climb;
      if (-crest > T.airFrom && q.airWait <= 0 && over < 0 && q.phase === Slide.None && q.stride < 0) {
        q.up = true; q.air = 0; q.vy = climb + clamp(0.55 + (-crest - T.airFrom) * 0.7, 0.55, 1.5);        // the legs let the board go light
      }
    }
    // normal under the board, eased so that the rider never twitches
    let nx = road.nx, ny = road.ny, nz = road.nz;
    if (over > 0 && !bridge) {
      const h = 0.6, fx = Math.sin(q.yaw), fz = Math.cos(q.yaw), sx = -fz * h, sz = fx * h;
      const along = climb / Math.max(q.v, 0.5), side = over > BLEND
        ? (ground.height(q.x + sx, q.z + sz) - ground.height(q.x - sx, q.z - sz)) / (2 * h)
        : -Math.tan(road.bank) - Math.sign(q.d) * SHOULDER_FALL;
      nx = -fx * along + fz * side; nz = -fz * along - fx * side; ny = 1;
      const l = 1 / Math.sqrt(nx * nx + 1 + nz * nz); nx *= l; ny *= l; nz *= l;
    }
    q.nx += (nx - q.nx) * K_NORMAL; q.ny += (ny - q.ny) * K_NORMAL; q.nz += (nz - q.nz) * K_NORMAL;
    const pace = clamp01(q.v / 18), rough = surface === 'gravel' ? 0.7 : surface === 'grass' ? 1 : surface === 'concrete' ? 0.08 : 0.16;
    const wave = q.up ? -0.8 : clamp(crest / (0.25 * G), -0.9, 0.9) + (noise(q.s * 0.8, 3) * 0.6 + noise(q.s * 0.27, 5) * 0.4) * rough * pace;
    if (crack > 0 && !q.up && q.v > 5) {
      q.bumpV += 9 * crack * pace;
      if (crack > 0.45) hooks.emit({ type: 'bump', strength: crack * pace });
    }
    q.bumpV += ((wave - q.bump) * 420 - 24 * q.bumpV) * DT; q.bump += q.bumpV * DT;
  }

  /** Wobble, gravel, grass, rails and everything hard beside the road. */
  function trouble(surface: Surface, paved: boolean, was: number, beyond: number, bridge: boolean): void {
    const e = wrap(Math.atan2(road.tx, road.tz) - q.yaw), hw = track.halfWidth(q.s, q.d), over = Math.abs(q.d) - hw;
    // leaving the asphalt: remember why
    if (Math.abs(road.kappa) >= Math.abs(q.bend)) q.bend = road.kappa; else q.bend *= 1 - DT / 0.9;
    if (over > 0 && was <= 0) {
      q.tooFast = q.d * q.bend < 0 && Math.abs(q.bend) * q.v * q.v > 0.45 * G; q.outTuck = q.crouch > 0.6;
    }
    let grow = 0;
    if (q.v > T.wobbleFrom && q.phase === Slide.None) grow += (0.35 + 0.25 * (q.v - T.wobbleFrom)) * clamp01(1 - q.crouch * 1.6);
    grow += beyond * q.crouch * 0.9;
    if (surface === 'gravel' && q.wob < 0.45) grow += 1.4 * clamp01(q.v / 12);
    if (over > SHOULDER && q.v > T.offroadFrom && !bridge) { q.off += DT; grow += 1.1; } else q.off = Math.max(0, q.off - DT * 1.5);
    q.wob = clamp01(q.wob + (grow > 0 ? grow : -(0.55 + 0.9 * q.crouch + 0.4 * q.wob)) * DT);
    q.wobT = (q.wobT + TAU * (4.2 + 0.05 * q.v) * DT) % TAU;
    q.wildT = q.wob > 0.97 && paved ? q.wildT + DT : 0;
    q.railT -= DT;

    if (q.off > T.offroadTime) return crash(q.tooFast ? 'bend' : 'offroad');
    if (q.wildT > 0.6) return crash('highside');
    // standing beside the road, lost far from it, or going nowhere
    if (over > (q.v < 1.5 ? 0 : 5)) q.idle += q.v < 1.5 ? DT : DT * 0.6; else q.idle = 0;
    if (over <= 0 || Math.hypot(q.x - q.markX, q.z - q.markZ) > 3) { q.markX = q.x; q.markZ = q.z; q.markT = 0; } else q.markT += DT;
    if (q.idle > 2.4 || q.markT > 4) return respawn();

    const rail = (road.flags & (q.d < 0 ? TrackFlag.RailLeft : TrackFlag.RailRight)) !== 0, line = hw + fenceAt(q.s, bridge);
    if (!rail && !bridge) q.outside = Math.abs(q.d) > line;
    else if (q.outside && bridge) return q.v > 5 ? crash('offroad') : respawn();                      // beside the deck there is only air
    else {
      const side = q.outside ? 1 : -1, out = Math.sign(q.d), face = line + side * BODY;               // which side of the beam he is on
      if ((Math.abs(q.d) - face) * side < 0) {
        const p = q.d - out * face, tx = road.tx, tz = road.tz, l = 1 / Math.sqrt(tx * tx + tz * tz);
        q.x += tz * l * p; q.z -= tx * l * p; q.d = out * face;
        const into = -Math.sin(e) * out * side, way = Math.cos(e) < 0 ? -1 : 1;                       // sine of the angle toward the rail; up or down the road
        if (into > 0 && touch(into, 'rail')) deflect(into, Math.atan2(tx * way, tz * way) - side * out * way * 0.035);        // leaves it at two degrees
      }
    }
    const o = hazards.hit(q.x, q.y, q.z, BODY);
    if (o) strike(o);
  }

  /** Contact with something solid at an angle whose sine is `into`. True: a scrape, go on along it. */
  function touch(into: number, cause: CrashCause, soft = false): boolean {
    const hard = into * q.v;
    if ((soft ? hard > T.softSpeed : into > T.glance || hard > T.glanceSpeed) && q.v > 5) { crash(cause); return false; }
    q.v = Math.max(0, q.v - (soft ? 0.7 : 0.55) * hard - (q.railT > 0 ? 3 * DT : 0.9) * clamp01(q.v / 6));
    if (hard > 0.6) q.wob = Math.min(0.8, q.wob + 0.05 * hard);
    if (q.railT <= 0) { hooks.emit({ type: soft ? 'bump' : 'rail', strength: clamp01(0.25 + hard / 5) }); q.railT = soft ? 0.4 : 0.22; }
    return true;
  }

  /** A knock turns the way he travels at once; the board still points where it did and swings after it. Square to it he just stands, and turns round on one foot. */
  function deflect(into: number, yaw: number): void {
    if (into > 0.75) { q.v = Math.min(q.v, 0.4); return; }
    const turn = wrap(yaw - q.yaw);
    q.yaw += turn; q.ang = clamp(q.ang + turn, -1.5, 1.5);
  }

  function strike(o: Solid): void {
    const dx = q.x - o.x, dz = q.z - o.z, l = Math.hypot(dx, dz) || 1, reach = o.r + BODY;
    let nx = dx / l, nz = dz / l;
    const t = Math.hypot(road.tx, road.tz), out = Math.sign(q.d) || 1, rx = out * road.tz / t, rz = -out * road.tx / t;                 // toward the road
    // cliffs, bales and parked cars are walls along the road, not strings of beads
    if ((o.kind === 'cliff' || o.kind === 'prop' || o.kind === 'sign') && dx * rx + dz * rz > 0.5 * l) { nx = rx; nz = rz; }
    const into = -(Math.sin(q.yaw) * nx + Math.cos(q.yaw) * nz);
    q.tx = nx; q.tz = nz; q.what = o.what ?? '';
    if (into > 0 && !touch(into, o.kind === 'rock' ? 'rock' : o.kind === 'tree' ? 'tree' : o.kind === 'cliff' ? 'cliff' : 'pole', o.soft)) return;
    const along = dx * nx + dz * nz, p = Math.sqrt(Math.max(0, reach * reach - l * l + along * along)) - along; q.x += nx * p; q.z += nz * p;
    if (q.v < 2.5) {                                           // walks the board round it, on the side of the road
      const w = (nx * rz - nz * rx > 0 ? 1.2 : -1.2) * DT; q.x -= nz * w; q.z += nx * w;
    }
    if (into > 0) {                                            // turn along the tangent, just off it
      const side = Math.sin(q.yaw) * nz - Math.cos(q.yaw) * nx > 0 ? 1 : -1;
      deflect(into, Math.atan2(nz * side + nx * 0.05, -nx * side + nz * 0.05));
    }
  }

  function crash(cause: CrashCause, nx = q.tx, nz = q.tz): void {
    if (st.crash || q.auto) return;
    endSlideDirty();
    const [title, hint] = words(cause, q.tooFast, q.outTuck, q.what);
    st.crash = { cause, time: 0, speed: q.v, x: q.x, y: q.y, z: q.z, spin: 0 };
    const solid = cause !== 'bend' && cause !== 'offroad' && cause !== 'highside';
    let vx = Math.sin(q.yaw) * q.v, vz = Math.cos(q.yaw) * q.v;
    if (solid && cause !== 'rail') {                           // thrown back off what was hit
      const into = Math.min(0, vx * nx + vz * nz); vx = (vx - 1.25 * into * nx) * 0.5; vz = (vz - 1.25 * into * nz) * 0.5;
    } else if (cause === 'rail') { const l = Math.hypot(road.tx, road.tz), f = (vx * road.tx + vz * road.tz) / l * 0.7; vx = road.tx / l * f; vz = road.tz / l * f; }
    q.tx = vx; q.tz = vz; q.vy = 1 + 0.05 * q.v; q.up = true; q.asked = false; q.phase = Slide.None; q.ang = 0; q.angV = 0; q.mix = 0; q.stride = -1; q.pushes = 0;
    q.spin = 5 + 0.3 * q.v;
    hooks.emit({ type: 'crash', cause, title, hint });
    publish(st.surface, 0, coast);
  }
  function endSlideDirty(): void { if (q.phase !== Slide.None) { q.dirty = true; endSlide(); } }

  /** Rolling and sliding on the ground after a crash. */
  function tumble(): void {
    const c = st.crash!; c.time += DT;
    const v = Math.hypot(q.tx, q.tz), bridge = (track.flagsAt(q.s) & TrackFlag.Bridge) !== 0;
    if (v > 0) {
      const over = Math.abs(q.d) - track.halfWidth(q.s, q.d), f = Math.max(0, 1 - (over > SHOULDER ? 9 : over > 0 ? 8 : 6.4) * (q.up ? 0.4 : 1) * DT / v);
      q.tx *= f; q.tz *= f; q.x += q.tx * DT; q.z += q.tz * DT;
    }
    track.projectTo(q.x, q.z, q.s, at); if (Math.abs(at.s - q.s) < PASS) { q.s = at.s; q.d = at.d; }
    const flags = track.flagsAt(q.s), rail = (flags & (q.d < 0 ? TrackFlag.RailLeft : TrackFlag.RailRight)) !== 0;
    const face = track.halfWidth(q.s, q.d) + fenceAt(q.s, bridge) - 0.4;
    if (!rail && !bridge) q.outside = Math.abs(q.d) > face + 0.4;
    if ((rail || bridge) && !q.outside && Math.abs(q.d) > face) {                                     // rails catch the body
      track.at(q.s, road); const l = 1 / Math.hypot(road.tx, road.tz), p = q.d - Math.sign(q.d) * face, along = (q.tx * road.tx + q.tz * road.tz) * l;
      q.x += road.tz * l * p; q.z -= road.tx * l * p; q.d -= p; q.tx = road.tx * l * along * 0.98; q.tz = road.tz * l * along * 0.98;
    }
    const o = hazards.hit(q.x, q.y, q.z, 0.35);
    if (o) {
      let nx = q.x - o.x, nz = q.z - o.z; const l = Math.hypot(nx, nz) || 1; nx /= l; nz /= l;
      const p = o.r + 0.35 - l, into = Math.min(0, q.tx * nx + q.tz * nz);
      q.x += nx * p; q.z += nz * p; q.tx = (q.tx - 1.3 * into * nx) * 0.8; q.tz = (q.tz - 1.3 * into * nz) * 0.8;
    }
    const y = heightAt(q.x, q.z, q.s, q.d, bridge);
    if (q.up) { q.vy -= G * DT; q.y += q.vy * DT; if (q.y <= y) { q.y = y; if (q.vy < -1.5) q.vy *= -0.25; else q.up = false; } } else if (y < q.y - 0.25) q.up = true; else { q.vy = (y - q.y) / DT; q.y = y; }
    const now = Math.hypot(q.tx, q.tz); q.v = now;
    q.spin *= 1 - DT * 1.1; c.spin += q.spin * clamp01(now / 3) * DT;
    q.crouch += (0 - q.crouch) * K_UP; q.arms = 0; q.lean *= 1 - K_UP; q.leanV = 0; q.wob = 0; q.bump *= 0.95; q.draft = 0;
    if ((q.asked && c.time >= T.respawnMin) || c.time >= T.respawnMax) { respawn(); return; }
    st.x = q.x; st.y = q.y; st.z = q.z; st.vx = q.tx; st.vy = q.up ? q.vy : 0; st.vz = q.tz; st.s = q.s; st.d = q.d; st.speed = now;
    st.lean = q.lean; st.crouch = q.crouch; st.board = 0; st.slide = 0; st.hand = 0; st.push = -1; st.brake = 0; st.bump = q.bump; st.draft = 0; st.wobble = 0; st.steer = 0;
    st.grounded = !q.up; st.flags = RiderFlags.Crashed;
  }

  /** Puts the rider on the road at s, rolling along it. */
  function place(s: number, d: number, v: number): void {
    track.at(s, road);
    const l = 1 / Math.hypot(road.tx, road.tz);
    q.s = s; q.d = d; q.x = road.x - road.tz * l * d; q.z = road.z + road.tx * l * d; q.y = track.surfaceY(s, d); q.yaw = Math.atan2(road.tx, road.tz); q.v = v;
    q.vy = 0; q.lean = 0; q.leanV = 0; q.crouch = 0; q.arms = 0; q.draft = 0; q.wob = 0; q.bump = 0; q.bumpV = 0; q.nx = road.nx; q.ny = road.ny; q.nz = road.nz;
    q.stride = -1; q.pushes = 0; q.phase = Slide.None; q.ang = 0; q.angV = 0; q.mix = 0; q.kick = 0; q.held = true; q.metres = 0; q.widest = 0; q.dirty = false; q.up = false; q.airWait = 0;
    q.off = 0; q.idle = 0; q.markT = 0; q.wildT = 0; q.railT = 0; q.bend = 0; q.tooFast = false; q.asked = false; q.goodT = 0; q.auto = false; q.halt = false;
    q.outside = Math.abs(d) > track.halfWidth(s, d) + RAIL; q.good = 0; goodS[0] = s; goodD[0] = d;                 // nothing from before counts as a good spot any more
    st.crash = null; publish('asphalt', 0, null);
  }

  function respawn(): void {
    const n = Math.max(0, q.good - 5) & 63, s = goodS[n] || goodS[q.good & 63], hw = track.halfWidth(s, 1);
    const home = q.auto; place(s, clamp(goodD[n], 0.8, hw - 1.1), T.respawnSpeed);
    q.auto = home; q.safe = 1.5; q.fresh = true; hooks.emit({ type: 'reset' });
  }

  /** After the finish: arms out, a slide if it gets tight, a few pushes if he came slowly, and a stop at the chosen spot. */
  function park(e: number): Controls {
    const left = q.stopS - q.s, need = q.v * q.v / (2 * Math.max(0.5, left)), look = 2 + q.v * 0.5;
    const goal = Math.atan((q.stopD - q.d) / look);
    coast.steer = clamp((goal - e + track.kappaAt(q.s + q.v * 0.25) * q.v * 0.2) * (1.2 + q.v * 0.3), -1, 1);
    if (q.v < 11 && need > 1.3) q.halt = true;
    coast.slide = need > (coast.slide ? 2.6 : 4.4) && q.v > 7; coast.brake = q.halt || q.v > 8; coast.tuck = q.v < 4.5 && !q.halt;
    return coast;
  }

  function publish(surface: Surface, beyond: number, c: Controls | null): void {
    const fx = Math.sin(q.yaw), fz = Math.cos(q.yaw), flat = Math.sqrt(Math.max(0.2, 1 - (q.v > 1 ? (q.vy / q.v) ** 2 : 0)));
    st.x = q.x; st.y = q.y; st.z = q.z; st.vx = fx * q.v * flat; st.vz = fz * q.v * flat; st.vy = q.vy; st.yaw = q.yaw; st.speed = q.v; st.s = q.s; st.d = q.d;
    st.nx = q.nx; st.ny = q.ny; st.nz = q.nz; st.grounded = !q.up; st.surface = surface;
    const drift = beyond * T.driftAngle * Math.sign(q.lean);
    st.board = -q.ang - drift + 0.12 * q.wob * Math.sin(q.wobT);
    st.lean = clamp(lerp(q.lean, q.dir * 0.95, q.mix), -1, 1); st.crouch = clamp01(q.crouch); st.steer = c ? clamp(c.steer, -1, 1) : 0;
    st.slide = Math.max(smooth(4 * RAD, 42 * RAD, Math.abs(q.ang)), 0.45 * beyond);
    const down = q.phase === Slide.Hold; st.hand = down ? (q.dir as 1 | -1) : 0; if (down) hand();
    st.push = q.stride; st.brake = q.arms; st.bump = clamp(q.bump, -1, 1); st.draft = q.draft; st.wobble = q.wob;
    st.flags = (q.stride >= 0 ? RiderFlags.Pushing : 0) | (q.up ? RiderFlags.Airborne : 0) | (down ? RiderFlags.HandDown : 0)
      | (q.arms > 0.4 ? RiderFlags.Braking : 0) | (q.draft > 0.25 ? RiderFlags.Drafting : 0) | (q.auto ? RiderFlags.Finished : 0);
  }

  return {
    st, q, step, place, respawn, crash, touch, deflect,
    ask() { q.asked = true; },
    start() { q.pushes = T.startPushes; },
    parkAt(s: number, d: number) { q.auto = true; q.stopS = s; q.stopD = d; },
  };
}

/** Share of the limit that is really turned into cornering: linear, then rounded off, never above 1. */
function hold(x: number): number {
  return x < 0.88 ? x : x > 1.12 ? 1 : 1 - (1.12 - x) * (1.12 - x) / 0.48;
}
/** Deceleration of a sliding board in g by its angle to the travel direction. */
function slideBrake(a: number): number {
  const deg = a / RAD;
  return deg < 55 ? T.brakeLow * Math.pow(deg / 55, 0.6) : T.brakeLow + (T.brakeHigh - T.brakeLow) * Math.min(1, (deg - 55) / 25);
}

function words(cause: CrashCause, tooFast: boolean, tucked: boolean, what: string): [string, string] {
  if (cause === 'bend') return ['Too fast for the bend', tucked ? 'Stand up before you turn, a tuck has less grip' : 'Hold space sooner'];
  const lesson = 'You were too fast for the bend, hold space sooner';
  switch (cause) {
    case 'rock': return ['Into the rock', tooFast ? lesson : 'Stay off the gravel'];
    case 'cliff': return ['Into the rock face', tooFast ? lesson : 'Leave room on the inside of the bend'];
    case 'tree': return ['Into a tree', tooFast ? lesson : 'Look where you want to go, not at the tree'];
    case 'pole': return [`Into ${what || 'a post'}`, tooFast ? lesson : 'Stay off the gravel'];
    case 'rail': return ['Into the guard rail', 'Slide before the bend, not in it'];
    case 'car': return ['Hit by traffic', 'Stay right of the yellow line'];
    case 'rider': return ['Tangled wheels', 'Leave half a metre when you pass'];
    case 'highside': return ['Thrown off the board', 'Steer into the slide before you let go of space'];
    default: return ['Off the road', 'Ease back before the gravel ends'];
  }
}
