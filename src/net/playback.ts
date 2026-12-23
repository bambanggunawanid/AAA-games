/** Smooth motion of one remote rider out of about 20 states a second that arrive unevenly.
 *
 *  States carry the sender's race clock, which is exact, while arrival times jitter.  The smallest "arrival minus
 *  race clock" of the last seconds marks an undelayed state; playback runs `delay` ms behind that.  The delay follows
 *  what the connection needs, 90 to 220 ms, by running the picture a few percent slower or faster, never by jumping.
 *  Between states: cubic Hermite on position and velocity.  Past the newest state: on along the velocity, turning as
 *  before, for 250 ms, then ease to a stop.  When late data shows that a guess was wrong, the difference melts away
 *  without a jolt.
 *
 *  Measured at 25 m/s through bends of 70 m: 1 mm off the ridden line, never more than 3 mm, also with 200 ms of
 *  travel, 40 ms of jitter and every tenth update lost.  Drawn where the rider must be by now (`zero` below): 2 cm off
 *  its true place at 60 ms of travel and 15 ms of jitter, 3 cm at 100 and 30.  tests/net/riders.test.ts repeats this.
 *  What nobody can foresee is a rider who hits something at full speed: he is drawn 1.5 to 2.5 m too far for a fifth to
 *  a quarter of a second. */
import { createFloor, approach } from './clock.ts';
import { wrapAngle } from './protocol.ts';
import type { RiderNetState } from './types.ts';

export const MIN_DELAY = 90, MAX_DELAY = 220, MAX_AHEAD = 250;
const STOPPING = 180, MELT = 80;                         // ms, time constants
const SLOWER = 0.06, FASTER = 0.03;                      // how far playback may leave real time while the delay changes
const RESTART = 1500;                                    // a jump of the race clock by this much is a new ride
const SILENT = 6000;                                     // no news for this long: the rider is not drawn any more
const KEEP = 48, MEMORY = 128;                           // states, and arrivals the delay is judged by
const TURN = 14;                                         // m/s2, more than any rider can do on the road
const HIT = 5;                                           // m/s slower than guessed: no brake does that, the rider ran into something

const LINEAR = ['vx', 'vy', 'vz', 'lean', 'crouch', 'slide', 'steer', 's'] as const;
const MOVES = [['x', 'vx'], ['y', 'vy'], ['z', 'vz']] as const, TURNS = ['yaw', 'board'] as const, POSE = ['lean', 'crouch', 'slide', 'steer'] as const;

/** A respawn or a new start: further apart than riding could explain. */
function leapt(a: RiderNetState, b: RiderNetState): boolean {
  const reach = Math.max(Math.hypot(a.vx, a.vy, a.vz), Math.hypot(b.vx, b.vy, b.vz)) * (b.t - a.t) / 1000 * 1.5 + 4;
  return Math.hypot(b.x - a.x, b.y - a.y, b.z - a.z) > reach;
}

function between(a: RiderNetState, b: RiderNetState, t: number, out: RiderNetState): void {
  const span = b.t - a.t, u = (t - a.t) / span, h = span / 1000, uu = u * u, uuu = uu * u;
  const p1 = 3 * uu - 2 * uuu, p0 = 1 - p1, m0 = (uuu - 2 * uu + u) * h, m1 = (uuu - uu) * h;
  out.x = p0 * a.x + m0 * a.vx + p1 * b.x + m1 * b.vx;
  out.y = p0 * a.y + m0 * a.vy + p1 * b.y + m1 * b.vy;
  out.z = p0 * a.z + m0 * a.vz + p1 * b.z + m1 * b.vz;
  for (const k of LINEAR) out[k] = a[k] + (b[k] - a[k]) * u;
  out.yaw = wrapAngle(a.yaw + wrapAngle(b.yaw - a.yaw) * u);
  out.board = wrapAngle(a.board + wrapAngle(b.board - a.board) * u);
  out.t = t; out.flags = a.flags; out.score = a.score;
}

function beyond(a: RiderNetState, before: RiderNetState | undefined, t: number, out: RiderNetState): void {
  const ahead = Math.max(0, t - a.t), run = Math.min(ahead, MAX_AHEAD) / 1000, over = Math.max(0, ahead - MAX_AHEAD);
  let ax = 0, ay = 0, az = 0;
  if (before && a.t - before.t < 250 && !leapt(before, a)) {
    const k = 1000 / (a.t - before.t);
    ax = (a.vx - before.vx) * k; ay = (a.vy - before.vy) * k; az = (a.vz - before.vz) * k;
    const size = Math.hypot(ax, ay, az), cap = size > TURN ? TURN / size : 1;
    ax *= cap; ay *= cap; az *= cap;
  }
  Object.assign(out, a);
  const vx = a.vx + ax * run, vy = a.vy + ay * run, vz = a.vz + az * run;
  const coast = STOPPING / 1000 * (1 - Math.exp(-over / STOPPING)), fade = Math.exp(-over / STOPPING);
  out.x = a.x + (a.vx + 0.5 * ax * run) * run + vx * coast;
  out.y = a.y + (a.vy + 0.5 * ay * run) * run + vy * coast;
  out.z = a.z + (a.vz + 0.5 * az * run) * run + vz * coast;
  out.s = a.s + Math.hypot(a.vx, a.vz) * (run + coast);
  if (Math.hypot(a.vx, a.vz) > 1) out.yaw = wrapAngle(a.yaw + Math.atan2(vx, vz) - Math.atan2(a.vx, a.vz));
  out.vx = vx * fade; out.vy = vy * fade; out.vz = vz * fade;
  out.t = t;
}

export interface Playback {
  /** States of one presence, newest first, as they arrived at local time `now`. */
  push(states: readonly RiderNetState[], now: number): void;
  /** The rider at local time `now`.  With `zero`, the local time of race clock 0, it is drawn where it must be by now
   *  instead of `delay` plus the travel time ago, as far as a guess of 250 ms reaches. */
  sample(now: number, out: RiderNetState, zero?: number): RiderNetState | null;
  readonly delay: number;                                // ms behind an undelayed state, for tests and statistics
  readonly last: RiderNetState | null;                   // the newest state that really came, however old it is
}

export function createPlayback(): Playback {
  const states: RiderNetState[] = [];                    // oldest first
  const floor = createFloor(6000, 6);
  const needs: number[] = [];                            // delay that would have been enough, per arrival
  let arrived = 0, delay = 120, lag = NaN, lastNow = NaN;
  let drawn = false, lastT = 0;
  const shown = {} as RiderNetState, probe = {} as RiderNetState;        // what the last call returned, and a scratch pad

  function restart(): void { states.length = needs.length = 0; floor.clear(); lag = NaN; drawn = false; delay = 120; }

  function path(t: number, out: RiderNetState): void {
    let i = states.length - 1;
    while (i > 0 && states[i].t > t) i--;
    const a = states[i], b = states[i + 1];
    if (t <= a.t) { Object.assign(out, a); out.t = t; }
    else if (b && !leapt(a, b)) between(a, b, t, out);
    else beyond(a, states[i - 1], t, out);
  }

  function adapt(now: number, need: number): void {
    needs.push(need);
    if (needs.length > MEMORY) needs.shift();
    if (needs.length < 6) return;
    const sorted = [...needs].sort((a, b) => a - b), want = sorted[Math.floor((sorted.length - 1) * 0.97)] + 8;
    delay = Math.min(MAX_DELAY, Math.max(MIN_DELAY, want, delay - (now - arrived) * 0.01));
  }

  return {
    get delay() { return delay; }, get last() { return states[states.length - 1] ?? null; },
    push(news, now) {
      const head = news[0], before = news[1];
      if (!head) return;
      let last: RiderNetState | undefined = states[states.length - 1];
      if (last && Math.abs(head.t - last.t) > RESTART) { restart(); last = undefined; }
      if (last && head.t <= last.t) return;
      floor.add(now, now - head.t);
      if (last) adapt(now, now - floor.get(now) - last.t);
      const missed = before && before.t < head.t - 2 && before.t > head.t - RESTART && (!last || before.t > last.t + 2);
      for (const s of missed ? [before, head] : [head]) {
        if (last && leapt(last, s)) drawn = false;       // put back on the road: a cut, not a glide
        states.push(last = s);
      }
      if (states.length > KEEP) states.splice(0, states.length - KEEP);
      arrived = now;
    },
    sample(now, out, zero) {
      if (!states.length || now - arrived > SILENT) { drawn = false; return null; }
      const dt = Number.isNaN(lastNow) ? 0 : Math.max(0, now - lastNow);
      const smooth = floor.get(now) + delay, want = zero === undefined ? smooth : Math.max(zero, smooth - MAX_AHEAD);
      const head = states[states.length - 1], still = Math.hypot(head.vx, head.vy, head.vz) < 0.3;     // nobody can see time jump then
      const jump = still || !(Math.abs(want - lag) < 500);
      lag = jump ? want : approach(lag, want, dt * (want > lag ? SLOWER : FASTER));
      const t = now - lag;
      if (drawn) path(jump ? t : lastT, probe);
      path(t, out);
      // The path as it is known now, at the moment drawn last: any difference to that picture is a wrong guess.
      if (drawn && Math.hypot(shown.x - probe.x, shown.y - probe.y, shown.z - probe.z) < 12) {
        const u = dt / MELT, rest = Math.exp(-u), hit = Math.hypot(shown.vx, shown.vy, shown.vz) - Math.hypot(probe.vx, probe.vy, probe.vz) > HIT;
        // Place and speed like a damped spring, so that not even the speed jumps, except when it did jump ...
        for (const [k, v] of MOVES) {
          const e = shown[k] - probe[k], w = hit ? -e : (shown[v] - probe[v]) * MELT / 1000, c = (e + w) * u;
          out[k] += (e + c) * rest; out[v] += (w - c) * rest * 1000 / MELT;
        }
        // ... and the pose on the shortest way.
        for (const k of TURNS) out[k] = wrapAngle(out[k] + wrapAngle(shown[k] - probe[k]) * rest);
        for (const k of POSE) out[k] += (shown[k] - probe[k]) * rest;
      }
      drawn = true; lastNow = now; lastT = t;
      Object.assign(shown, out);
      return out;
    },
  };
}
