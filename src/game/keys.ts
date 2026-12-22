import { clamp } from './math.ts';

/** Keyboard steering as an analogue value: about 90 ms from straight to full, 60 ms back, so a tap makes a small correction. */
export const RAMP_IN = 0.09, RAMP_OUT = 0.06;
export function rampSteer(now: number, goal: number, dt: number): number {
  // changing sides first lets go, then turns in
  const away = goal === 0 || now * goal < 0, step = dt / (away ? RAMP_OUT : RAMP_IN), next = away && goal !== 0 ? 0 : goal;
  const v = now + clamp(next - now, -step, step);
  return away && goal !== 0 && v === 0 ? clamp(goal, -(step - Math.abs(now)) * RAMP_OUT / RAMP_IN, (step - Math.abs(now)) * RAMP_OUT / RAMP_IN) : v;
}
