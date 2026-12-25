/** What a car, a rock or a tree is to somebody who runs into it: how far a point is from its outside, and which way is out.
 *
 *  tools/bake-cars.mjs measures the drawn cars into public/assets/world/cars.png. The app reads it with decodePng() and hands the pixels to readShapes();
 *  without the file boxShapes() gives plain bodies of the same size, so that nothing else has to know the difference.
 *  tools/bake-nature.mjs does the same with rocks and trees (nature.png, readNature()). They are only for bodies; whoever rides keeps out of plain cylinders (obstacles.ts), which also stand in without the file.
 *  A shape lives in the frame of its car: metres, front +Z, up +Y, left +X, y = 0 on the road; frameOf() puts that frame into the world as app/stage.ts draws it.
 *  Solid is what looks solid. The shape goes down to the road and on below it, so nothing slips underneath. */
import type { CarView } from './types.ts';

export type CarKind = CarView['kind'];
/** What of a car counts here. */
export type CarPose = Pick<CarView, 'kind' | 'x' | 'y' | 'z' | 'yaw' | 'pitch' | 'roll'>;
export interface Shape {
  /** Distances in metres at the points of a grid, negative within; order x, y, z. */
  readonly f: Float32Array;
  readonly nx: number; readonly ny: number; readonly nz: number; readonly step: number;
  readonly x0: number; readonly y0: number; readonly z0: number;
  /** The box around the solid part above the road. */
  readonly min: readonly [number, number, number]; readonly max: readonly [number, number, number];
  /** Height of its outside seen from above, order x, z; 0 beside it. */
  readonly top: Float32Array;
}
export type Shapes = Readonly<Record<CarKind, Shape>> & { /** Rocks and trees by the name of their model. */ readonly nature?: ReadonlyMap<string, Shape> };
const KINDS: readonly CarKind[] = ['wagon', 'van', 'pickup'];
/** What nature.png holds, in this order: LIST in tools/bake-nature.mjs. */
export const NATURE: readonly string[] = [...'abcdef'].map(k => `rock_${k}`).concat('rock_mossy', 'outcrop_a', 'outcrop_b', 'oak_a', 'oak_b', 'oak_c', 'cypress_a', 'cypress_b', 'pine_a', 'pine_b', 'euca_a', 'euca_b');

/** Bytes to metres, see tools/bake-cars.mjs. */
const METRES = Float32Array.from({ length: 256 }, (_, b) => { const a = Math.abs(b - 128); return (b < 128 ? -1 : 1) * (a <= 64 ? a / 200 : 0.32 + (a - 64) * 0.015); });

function shape(f: Float32Array, [nx, ny, nz]: number[], step: number, [x0, y0, z0]: number[]): Shape {
  const min: [number, number, number] = [9, 9, 9], max: [number, number, number] = [-9, -9, -9];
  for (let x = 0, i = 0; x < nx; x++) for (let y = 0; y < ny; y++) for (let z = 0; z < nz; z++, i++) if (f[i] < 0 && y0 + y * step > 0) {
    const p = [x0 + x * step, y0 + y * step, z0 + z * step]; for (let a = 0; a < 3; a++) { min[a] = Math.min(min[a], p[a]); max[a] = Math.max(max[a], p[a]); }
  }
  const top = new Float32Array(nx * nz);
  for (let x = 0; x < nx; x++) for (let z = 0; z < nz; z++) for (let y = ny - 2; y >= 0; y--) { const i = (x * ny + y) * nz + z; if (f[i] < 0) { top[x * nz + z] = Math.max(0, y0 + (y + f[i] / (f[i] - f[i + nz])) * step); break; } }
  return { f, nx, ny, nz, step, x0, y0, z0, min, max, top };
}
/** How high the car is at (x, z) of its own frame, 0 beside it. */
export const topAt = (s: Shape, x: number, z: number): number => { const i = Math.round((x - s.x0) / s.step), k = Math.round((z - s.z0) / s.step); return i < 0 || k < 0 || i >= s.nx || k >= s.nz ? 0 : s.top[i * s.nz + k]; };

/** The baked shapes from the pixels of cars.png, or null when that is not what the picture holds. */
export function readShapes(p: { w: number; h: number; data: ArrayLike<number> }): Shapes | null {
  const u = (i: number) => p.data[i * 2] * 256 + p.data[i * 2 + 1], n = [u(3), u(4), u(5)], size = n[0] * n[1] * n[2];
  if (u(0) !== 1 || u(1) !== KINDS.length || n[2] !== p.w || p.data.length < p.w + size * KINDS.length) return null;
  const at = [6, 7, 8].map(i => (u(i) - 32768) / 1000);
  return Object.fromEntries(KINDS.map((k, c) => { const f = new Float32Array(size), from = p.w + c * size; for (let i = 0; i < size; i++) f[i] = METRES[p.data[from + i]]; return [k, shape(f, n, u(2) / 1000, at)]; })) as Record<CarKind, Shape>;
}

/** Rocks and trees from the pixels of nature.png, or null when that is not what the picture holds. */
export function readNature(p: { w: number; h: number; data: ArrayLike<number> }): ReadonlyMap<string, Shape> | null {
  const u = (i: number) => p.data[i * 2] * 256 + p.data[i * 2 + 1], count = u(1), out = new Map<string, Shape>(); if (u(0) !== 1 || count !== NATURE.length) return null; let row = Math.ceil((2 + 7 * count) * 2 / p.w);
  for (let c = 0; c < count; c++) {
    const o = 2 + c * 7, n = [u(o + 1), u(o + 2), u(o + 3)], f = new Float32Array(n[0] * n[1] * n[2]); if (n[2] > p.w || (row + n[0] * n[1]) * p.w > p.data.length) return null;
    for (let r = 0; r < n[0] * n[1]; r++, row++) for (let z = 0; z < n[2]; z++) f[r * n[2] + z] = METRES[p.data[row * p.w + z]]; out.set(NATURE[c], shape(f, n, u(o) / 1000, [4, 5, 6].map(i => (u(o + i) - 32768) / 1000)));
  }
  return out;
}

/** Bonnet, cabin and tail as boxes: half width, then height, back and front of each. */
const BOXES: Record<CarKind, readonly (readonly [number, number, number, number])[]> = {
  wagon: [[0.93, 0.95, -2.72, 2.72], [0.76, 1.55, -2.35, 0.6]], van: [[0.92, 1.3, -2.25, 2.38], [0.85, 1.95, -2.2, 1.9]], pickup: [[0.87, 0.98, -2.4, 2.42], [0.72, 1.55, -0.55, 0.65]],
};
/** Stand-ins for the time before the file is there. */
export function boxShapes(step = 0.12): Shapes {
  const at = [-1.68, -0.24, -3.36], n = at.map((a, i) => Math.round(((i === 1 ? 2.52 : -a) - a) / step) + 1);
  return Object.fromEntries(KINDS.map(k => {
    const f = new Float32Array(n[0] * n[1] * n[2]);
    for (let x = 0, i = 0; x < n[0]; x++) for (let y = 0; y < n[1]; y++) for (let z = 0; z < n[2]; z++, i++) {
      let d = 9;
      for (const [w, h, z0, z1] of BOXES[k]) {
        const u = Math.abs(at[0] + x * step) - w, v = at[1] + y * step - h, t = Math.max(z0 - at[2] - z * step, at[2] + z * step - z1), out = Math.hypot(Math.max(u, 0), Math.max(v, 0), Math.max(t, 0));
        d = Math.min(d, out > 0 ? out : Math.max(u, v, t));
      }
      f[i] = d;
    }
    return [k, shape(f, n, step, at)];
  })) as Record<CarKind, Shape>;
}

/** Metres from (x, y, z) in the frame of the car to its outside, negative within. `out` becomes the unit vector that leads away from the car.
 *  Beyond the grid, half a metre around the car, the distance may be too small but never too large. */
export function probe(s: Shape, x: number, y: number, z: number, out: Float64Array): number {
  const k = 1 / s.step, f = s.f; let u = (x - s.x0) * k, v = (y - s.y0) * k, w = (z - s.z0) * k, ox = 0, oy = 0, oz = 0;
  const mx = s.nx - 1.0001, my = s.ny - 1.0001, mz = s.nz - 1.0001;
  if (u < 0) { ox = u; u = 0; } else if (u > mx) { ox = u - mx; u = mx; } if (v < 0) v = 0; else if (v > my) { oy = v - my; v = my; } if (w < 0) { oz = w; w = 0; } else if (w > mz) { oz = w - mz; w = mz; }
  const i = u | 0, j = v | 0, l = w | 0, a = u - i, b = v - j, c = w - l, sx = s.ny * s.nz, sy = s.nz, q = i * sx + j * sy + l;
  const d000 = f[q], d001 = f[q + 1], d010 = f[q + sy], d011 = f[q + sy + 1], d100 = f[q + sx], d101 = f[q + sx + 1], d110 = f[q + sx + sy], d111 = f[q + sx + sy + 1];
  const e00 = d000 + (d001 - d000) * c, e01 = d010 + (d011 - d010) * c, e10 = d100 + (d101 - d100) * c, e11 = d110 + (d111 - d110) * c, g0 = e00 + (e01 - e00) * b, g1 = e10 + (e11 - e10) * b;
  let gx = g1 - g0, gy = (e01 - e00) * (1 - a) + (e11 - e10) * a, gz = ((d001 - d000) * (1 - b) + (d011 - d010) * b) * (1 - a) + ((d101 - d100) * (1 - b) + (d111 - d110) * b) * a, d = g0 + (g1 - g0) * a;
  const n = Math.sqrt(gx * gx + gy * gy + gz * gz); if (n < 1e-9) { gx = 0; gy = 1; gz = 0; } else { gx /= n; gy /= n; gz /= n; }
  if (ox !== 0 || oy !== 0 || oz !== 0) {
    ox *= s.step; oy *= s.step; oz *= s.step; const in_ = Math.max(d, 0); d = Math.sqrt(ox * ox + oy * oy + oz * oz + in_ * in_); gx = gx * in_ + ox; gy = gy * in_ + oy; gz = gz * in_ + oz;
    const l = 1 / Math.sqrt(gx * gx + gy * gy + gz * gz); gx *= l; gy *= l; gz *= l;
  }
  out[0] = gx; out[1] = gy; out[2] = gz; return d;
}

/** The frame of a car in the world: its X, Y and Z axis and its origin, twelve numbers. The turn is Ry(yaw) Rx(-pitch) Rz(roll). */
export function frameOf(c: CarPose, m: Float64Array, at = 0): Float64Array {
  const sy = Math.sin(c.yaw), cy = Math.cos(c.yaw), sp = Math.sin(-c.pitch), cp = Math.cos(c.pitch), sr = Math.sin(c.roll), cr = Math.cos(c.roll);
  m[at] = cy * cr + sy * sp * sr; m[at + 1] = cp * sr; m[at + 2] = cy * sp * sr - sy * cr; m[at + 3] = sy * sp * cr - cy * sr; m[at + 4] = cp * cr; m[at + 5] = sy * sr + cy * sp * cr; m[at + 6] = sy * cp; m[at + 7] = -sp;
  m[at + 8] = cy * cp; m[at + 9] = c.x; m[at + 10] = c.y; m[at + 11] = c.z; return m;
}

const own = new Float64Array(3);
/** The same for a point of the world and a car in its frame `m`, or for a rock that is `k` times as large as its model; the way out is given in the world, too. */
export function distanceTo(s: Shape, m: Float64Array, at: number, x: number, y: number, z: number, out: Float64Array, k = 1): number {
  const dx = (x - m[at + 9]) / k, dy = (y - m[at + 10]) / k, dz = (z - m[at + 11]) / k;
  const d = probe(s, dx * m[at] + dy * m[at + 1] + dz * m[at + 2], dx * m[at + 3] + dy * m[at + 4] + dz * m[at + 5], dx * m[at + 6] + dy * m[at + 7] + dz * m[at + 8], own), a = own[0], b = own[1], c = own[2];
  out[0] = a * m[at] + b * m[at + 3] + c * m[at + 6]; out[1] = a * m[at + 1] + b * m[at + 4] + c * m[at + 7]; out[2] = a * m[at + 2] + b * m[at + 5] + c * m[at + 8]; return d * k;
}
