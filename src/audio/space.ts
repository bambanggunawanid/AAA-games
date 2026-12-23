/** Where a sound is and how it moves: Doppler, level, direction, closest approach, and which few of many sources get a voice.
 *  Pure maths on plain numbers, nothing here allocates per frame. */
import type { AudioFrame } from './types.ts';

export const SOUND_SPEED = 343;
type Listener = AudioFrame['listener'];
export interface Source { x: number; y: number; z: number; vx: number; vy: number; vz: number }

/** Direction and distance of one source as heard now. */
export interface Heard {
  dist: number;                                // m
  pan: number;                                 // -1 left .. 1 right, sine of the angle to straight ahead
  back: number;                                // 0 in front .. 1 straight behind
  ratio: number;                               // pitch factor from both movements
  closing: number;                             // m/s, positive while the gap shrinks
}

/** Pitch factor for a source and a listener that both move.  (nx, ny, nz) points from the listener to the source. */
export function doppler(nx: number, ny: number, nz: number, l: Pick<Listener, 'vx' | 'vy' | 'vz'>, s: Pick<Source, 'vx' | 'vy' | 'vz'>): number {
  const toward = l.vx * nx + l.vy * ny + l.vz * nz;                          // listener runs at the source
  const away = s.vx * nx + s.vy * ny + s.vz * nz;                            // source runs from the listener
  return Math.min(2, Math.max(0.5, (SOUND_SPEED + toward) / (SOUND_SPEED + away)));
}

export function hear(l: Listener, s: Source, out: Heard): Heard {
  const dx = s.x - l.x, dy = s.y - l.y, dz = s.z - l.z, dist = Math.hypot(dx, dy, dz), k = 1 / Math.max(dist, 0.5);
  const nx = dx * k, ny = dy * k, nz = dz * k;
  // Right of the view direction, level with the ground: forward x up.
  const h = Math.hypot(l.fx, l.fz) || 1, rx = -l.fz / h, rz = l.fx / h;
  out.dist = dist;
  out.pan = nx * rx + nz * rz;
  out.back = Math.max(0, -(nx * l.fx + ny * l.fy + nz * l.fz));
  out.ratio = doppler(nx, ny, nz, l, s);
  out.closing = (l.vx - s.vx) * nx + (l.vy - s.vy) * ny + (l.vz - s.vz) * nz;
  return out;
}

/** Level of a source of the given size: full inside `near`, then a little gentler than 1/r so that cars announce themselves. */
export const fade = (dist: number, near: number, far: number): number =>
  dist >= far ? 0 : Math.pow(near / Math.max(dist, near), 0.92) * Math.min(1, (far - dist) / (far * 0.25));

/** Time until the gap between two movers is smallest (s, negative = already past) and how wide it is then (m). */
export function approach(l: Listener, s: Source, out: { time: number; gap: number; speed: number }): typeof out {
  const dx = s.x - l.x, dy = s.y - l.y, dz = s.z - l.z, vx = s.vx - l.vx, vy = s.vy - l.vy, vz = s.vz - l.vz, v2 = vx * vx + vy * vy + vz * vz;
  const t = v2 > 1e-6 ? -(dx * vx + dy * vy + dz * vz) / v2 : 0;
  out.time = t; out.speed = Math.sqrt(v2); out.gap = Math.hypot(dx + vx * t, dy + vy * t, dz + vz * t);
  return out;
}

/** Gives the nearest sources a voice and lets each keep it: voice i plays list[slot[i]], or nothing when slot[i] < 0.
 *  A voice is only handed on after it has been silent for `rest` seconds, so nothing jumps. */
export function allocator(voices: number, reach: number, rest = 0.2) {
  const ids: (string | number | null)[] = Array(voices).fill(null), slot = new Int32Array(voices).fill(-1), idle = new Float64Array(voices).fill(1e9);
  const near: number[] = Array(voices).fill(-1);
  type Spot = { id: string | number; x: number; y: number; z: number };
  const d2 = (s: Spot, l: Listener) => { const x = s.x - l.x, y = s.y - l.y, z = s.z - l.z; return x * x + y * y + z * z; };
  return (list: readonly Spot[], l: Listener, dt: number): Int32Array => {
    let count = 0;
    for (let i = 0; i < list.length; i++) {
      const d = d2(list[i], l);
      if (d > reach * reach) continue;
      let k = count < voices ? count++ : d < d2(list[near[voices - 1]], l) ? voices - 1 : -1;
      if (k < 0) continue;
      while (k > 0 && d2(list[near[k - 1]], l) > d) { near[k] = near[k - 1]; k--; }
      near[k] = i;
    }
    for (let v = 0; v < voices; v++) {
      slot[v] = -1;
      if (ids[v] !== null) for (let k = 0; k < count; k++) if (near[k] >= 0 && list[near[k]].id === ids[v]) { slot[v] = near[k]; near[k] = -1; break; }
      if (slot[v] < 0) { if (ids[v] !== null) { ids[v] = null; idle[v] = 0; } idle[v] += dt; }
    }
    for (let k = 0; k < count; k++) {
      if (near[k] < 0) continue;
      for (let v = 0; v < voices; v++) if (slot[v] < 0 && idle[v] > rest) { slot[v] = near[k]; ids[v] = list[near[k]].id; break; }
    }
    return slot;
  };
}
