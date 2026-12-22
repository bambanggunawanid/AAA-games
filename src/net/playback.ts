/** Smooth motion of one remote rider out of about 20 states a second that arrive unevenly.
 *
 *  States carry the sender's race clock, which is exact, while arrival times jitter.  The smallest "arrival minus
 *  race clock" of the last seconds marks an undelayed state; playback runs `delay` ms behind that.  The delay follows
 *  what the connection needs, 90 to 220 ms, by running the picture a few percent slower or faster, never by jumping.
 *  Between states: cubic Hermite on position and velocity.  Past the newest state: on along the velocity, turning as
 *  before, for 250 ms, then ease to a stop.  When late data shows that a guess was wrong, the difference melts away. */
import { createFloor, approach } from './clock.ts';
import { wrapAngle } from './protocol.ts';
import type { RiderNetState } from './types.ts';

export const MIN_DELAY = 90, MAX_DELAY = 220, MAX_AHEAD = 250;
const STOPPING = 180, MELT = 150;                        // ms, time constants
const SLOWER = 0.06, FASTER = 0.03;                      // how far playback may leave real time while the delay changes
const RESTART = 1500;                                    // a jump of the race clock by this much is a new ride
const SILENT = 6000;                                     // no news for this long: the rider is not drawn any more
const KEEP = 48, MEMORY = 128;                           // states, and arrivals the delay is judged by
const TURN = 14;                                         // m/s2, more than any rider can do on the road

const LINEAR = ['vx', 'vy', 'vz', 'lean', 'crouch', 'slide', 'steer', 's'] as const;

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
}

export function createPlayback(): Playback {
  const states: RiderNetState[] = [];                    // oldest first
  const floor = createFloor(6000, 6);
  const needs: number[] = [];                            // delay that would have been enough, per arrival
  let arrived = 0, delay = 120, lag = NaN, lastNow = NaN;
  let drawn = false, lastT = 0, sx = 0, sy = 0, sz = 0, syaw = 0;       // what the last call returned
  let ex = 0, ey = 0, ez = 0, eyaw = 0;                                  // rest of the last correction
  const probe = {} as RiderNetState;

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
    get delay() { return delay; },
    push(news, now) {
      const head = news[0], before = news[1];
      if (!head) return;
      let last: RiderNetState | undefined = states[states.length - 1];
      if (last && Math.abs(head.t - last.t) > RESTART) { restart(); last = undefined; }
      if (last && head.t <= last.t) return;
      floor.add(now, now - head.t);
      if (last) adapt(now, now - floor.get(now) - last.t);
      if (before && before.t < head.t - 2 && before.t > head.t - RESTART && (!last || before.t > last.t + 2)) states.push(before);
      states.push(head);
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
      if (drawn) {
        // The path as it is known now, at the moment drawn last: any difference to that picture is a wrong guess.
        path(jump ? t : lastT, probe);
        ex = sx - probe.x; ey = sy - probe.y; ez = sz - probe.z; eyaw = wrapAngle(syaw - probe.yaw);
        const rest = Math.hypot(ex, ey, ez) > 12 ? 0 : Math.exp(-dt / MELT);
        ex *= rest; ey *= rest; ez *= rest; eyaw *= rest;
      } else ex = ey = ez = eyaw = 0;
      path(t, out);
      out.x += ex; out.y += ey; out.z += ez; out.yaw = wrapAngle(out.yaw + eyaw);
      drawn = true; lastNow = now; lastT = t; sx = out.x; sy = out.y; sz = out.z; syaw = out.yaw;
      return out;
    },
  };
}
