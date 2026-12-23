/** How wide a rider is: the outline of what is drawn, seen from above, and how it meets circles, boxes and straight faces. */
import type { Solid } from './obstacles.ts';

/** Body; an arm; how far an arm reaches when the glove is down or both are spread. */
export const BODY = 0.3, ARM = 0.1, ARM_OUT = 0.52, TORSO = 0.24, TORSO_OUT = 0.35;
/** Things this much higher than the road also meet a body that leans over. */
export const HIGH = 0.95;
const ELBOW = 0.6;

export interface Posture {
  x: number; z: number; yaw: number;           // the middle of the board and the way he travels
  board: number;                               // angle of the board to it, as in RiderNetState
  lean: number;                                // -1 .. 1, positive to the right
  arms: number;                                // 0 .. 1 spread
  glove: number;                               // -1 .. 1 how far the left (-) or right hand has gone down to the road
}
export interface Touch { depth: number; nx: number; nz: number; px: number; pz: number; part: Limb }        // normal points to the rider, p = where they touch
export const enum Limb { Body, Board, Arm, Glove, Torso }

/** BOARD_L, BOARD_W: half sizes of the board, or of the ground that two shoes cover. */
export function createOutline(BOARD_L = 0.52, BOARD_W = 0.145) {
  let x = 0, z = 0, fx = 0, fz = 1, bx = 0, bz = 1, lean = 0, arms = 0, glove = 0;
  const t: Touch = { depth: 0, nx: 0, nz: 0, px: 0, pz: 0, part: Limb.Body };

  function set(p: Posture): void {
    x = p.x; z = p.z; fx = Math.sin(p.yaw); fz = Math.cos(p.yaw); bx = Math.sin(p.yaw + p.board); bz = Math.cos(p.yaw + p.board); lean = p.lean; arms = p.arms; glove = p.glove;
  }
  /** Reach of the outline toward (nx, nz), from the middle of the board. `high`: the face is higher than a hip. */
  function reach(nx: number, nz: number, high: boolean): number {
    const right = -fz * nx + fx * nz, side = Math.abs(right);
    let r = Math.max(BODY, Math.abs(bx * nx + bz * nz) * BOARD_L + Math.abs(-bz * nx + bx * nz) * BOARD_W, arms > 0 ? side * ARM_OUT * arms + ARM : 0);
    if (glove !== 0) r = Math.max(r, right * glove * ARM_OUT + ARM);
    if (high) r = Math.max(r, right * lean * TORSO_OUT + TORSO);
    return r;
  }

  const put = (depth: number, nx: number, nz: number, px: number, pz: number, part: Limb) => { if (depth > t.depth) { t.depth = depth; t.nx = nx; t.nz = nz; t.px = px; t.pz = pz; t.part = part; } };

  /** A round part of the body at `side` metres to his right. */
  function disc(o: Solid, side: number, r: number, part: Limb): void {
    const cx = x - fz * side, cz = z + fx * side, dx = cx - o.x, dz = cz - o.z, b = o.box;
    if (!b) { const l = Math.hypot(dx, dz) || 1e-6; put(o.r + r - l, dx / l, dz / l, o.x + dx / l * o.r, o.z + dz / l * o.r, part); return; }
    const u = dx * b.ux + dz * b.uz, v = dz * b.ux - dx * b.uz, su = u < 0 ? -1 : 1, sv = v < 0 ? -1 : 1, eu = su * u - b.hx, ev = sv * v - b.hz;
    if (eu >= r || ev >= r) return;
    let nu = 0, nv = 0, l: number;
    if (eu > 0 && ev > 0) { l = Math.hypot(eu, ev); if (l >= r) return; nu = su * eu / l; nv = sv * ev / l; } else if (eu > ev) { nu = su; l = eu; } else { nv = sv; l = ev; }
    const nx = nu * b.ux - nv * b.uz, nz = nu * b.uz + nv * b.ux;
    put(r - l, nx, nz, cx - nx * l, cz - nz * l, part);
  }

  function board(o: Solid): void {
    const dx = x - o.x, dz = z - o.z, b = o.box;
    if (!b) {                                                  // nearest point of the board to the middle of the circle
      const u = -(dx * bx + dz * bz), v = -(dz * bx - dx * bz), cu = Math.max(-BOARD_L, Math.min(BOARD_L, u)), cv = Math.max(-BOARD_W, Math.min(BOARD_W, v)), eu = cu - u, ev = cv - v, l = Math.hypot(eu, ev);
      if (l > 1e-6) { const nx = (eu * bx - ev * bz) / l, nz = (eu * bz + ev * bx) / l; put(o.r - l, nx, nz, o.x + nx * o.r, o.z + nz * o.r, Limb.Board); }
      else { const d = Math.hypot(dx, dz) || 1e-6; put(o.r + BOARD_W, dx / d, dz / d, o.x, o.z, Limb.Board); }
      return;
    }
    // two boxes: the axis on which they overlap least
    let best = Infinity, nx = 0, nz = 0;
    for (let i = 0; i < 4; i++) {
      const ax = i === 0 ? b.ux : i === 1 ? -b.uz : i === 2 ? bx : -bz, az = i === 0 ? b.uz : i === 1 ? b.ux : i === 2 ? bz : bx, d = dx * ax + dz * az;
      const lap = Math.abs(ax * bx + az * bz) * BOARD_L + Math.abs(-ax * bz + az * bx) * BOARD_W + Math.abs(ax * b.ux + az * b.uz) * b.hx + Math.abs(-ax * b.uz + az * b.ux) * b.hz - Math.abs(d);
      if (lap <= 0) return;
      if (lap < best - 1e-9) { best = lap; const s = d < 0 ? -1 : 1; nx = ax * s; nz = az * s; }
    }
    const lu = bx * nx + bz * nz, lv = -bz * nx + bx * nz, cu = Math.abs(lu) < 0.05 ? 0 : -Math.sign(lu) * BOARD_L, cv = Math.abs(lv) < 0.05 ? 0 : -Math.sign(lv) * BOARD_W;
    put(best, nx, nz, x + bx * cu - bz * cv + nx * best, z + bz * cu + bx * cv + nz * best, Limb.Board);
  }

  /** Deepest contact with o, or null. The result is reused by the next call. */
  function meet(o: Solid, y: number): Touch | null {
    if (y > o.y + o.h || y + 1.7 < o.y) return null;
    const dx = x - o.x, dz = z - o.z, far = o.r + 0.75;
    if (dx * dx + dz * dz > far * far) return null;
    t.depth = 0;
    const high = o.y + o.h > y + HIGH;
    disc(o, 0, BODY, Limb.Body); board(o);
    if (arms > 0.05 && o.y + o.h > y + ELBOW) { disc(o, ARM_OUT * arms, ARM, Limb.Arm); disc(o, -ARM_OUT * arms, ARM, Limb.Arm); }
    if (glove !== 0) disc(o, ARM_OUT * glove, ARM, Limb.Glove);
    if (high && Math.abs(lean) > 0.1) disc(o, TORSO_OUT * lean, TORSO, Limb.Torso);
    return t.depth > 0 ? t : null;
  }
  /** The same for somebody who rolls on the ground: a circle around (cx, cz). */
  function round(o: Solid, cx: number, y: number, cz: number, r: number): Touch | null {
    if (y > o.y + o.h || y + 1 < o.y) return null;
    x = cx; z = cz; t.depth = 0; disc(o, 0, r, Limb.Body); return t.depth > 0 ? t : null;
  }
  return { set, reach, meet, round };
}
export type Outline = ReturnType<typeof createOutline>;
