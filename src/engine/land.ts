/** The land as data: height maps, the road corridor, and height queries for the CPU side (physics, camera, grass anchors). */
import type { Track, Ground, TrackData } from '../game/types.ts';
import { type Files, decodePng } from './files.ts';
import { clamp, sat, smooth } from './math.ts';

export const NEAR = 4096, NEAR_N = 2048, FAR = 32768, FAR_N = 1024, SHOULDER = 2.2, BLEND = 6;

export interface WorldInfo {
  near: { min: number; max: number }; far: { min: number; max: number }; seaLevel: number; coast: [number, number][];
  poles?: number[][]; gulls?: [number, number, number, number][];
  shots?: { name: string; x: number; y: number; z: number; tx: number; ty: number; tz: number; s: number }[];
  parking?: unknown; landmarks?: unknown[];
}
export interface Land extends Ground {
  near: Float32Array; far: Float32Array; info: WorldInfo;
  /** Two floats per near texel: metres beyond the asphalt edge (negative on the road, 60 = far away), and how far the finished ground lies above the height map there. */
  road: Float32Array;
  /** Raw height map with bilinear filtering, without the road. */
  raw(x: number, z: number): number;
  edge(x: number, z: number): number;
}

/** What is added to the height map around the road, by distance beyond the asphalt edge. */
export const corridorWeight = (edge: number) => 1 - smooth(SHOULDER, BLEND, edge);

export async function loadLand(files: Files, track: Track): Promise<Land> {
  const [info, n, f] = await Promise.all([files.json<WorldInfo>('world/world.json'), files.bytes('world/height.png').then(decodePng), files.bytes('world/far_height.png').then(decodePng)]);
  const conv = (d: Uint8Array | Uint16Array, r: { min: number; max: number }) => { const o = new Float32Array(d.length), k = (r.max - r.min) / 65535; for (let i = 0; i < o.length; i++) o[i] = d[i] * k + r.min; return o; };
  const near = conv(n.data, info.near), far = conv(f.data, info.far), road = bakeRoad(track, near);
  const lerp = (a: Float32Array, N: number, size: number, x: number, z: number, step = 1, at = 0) => {
    const u = clamp((x / size + 0.5) * N - 0.5, 0, N - 1.001), v = clamp((z / size + 0.5) * N - 0.5, 0, N - 1.001), i = u | 0, j = v | 0, p = u - i, q = v - j, k = (j * N + i) * step + at, w = N * step;
    return (a[k] * (1 - p) + a[k + step] * p) * (1 - q) + (a[k + w] * (1 - p) + a[k + w + step] * p) * q;
  };
  const raw = (x: number, z: number) => (Math.max(Math.abs(x), Math.abs(z)) < NEAR / 2 - 1 ? lerp(near, NEAR_N, NEAR, x, z) : lerp(far, FAR_N, FAR, x, z));
  const inside = (x: number, z: number) => Math.max(Math.abs(x), Math.abs(z)) < NEAR / 2 - 4;
  const edge = (x: number, z: number) => (inside(x, z) ? lerp(road, NEAR_N, NEAR, x, z, 2, 0) : 60);
  return {
    near, far, info, road, raw, edge,
    height(x, z) { const h = raw(x, z), e = edge(x, z); return e < BLEND ? h + lerp(road, NEAR_N, NEAR, x, z, 2, 1) * corridorWeight(e) : h; },
  };
}

function bakeRoad(track: Track, near: Float32Array): Float32Array {
  const c = track.data.cols, n = track.data.count, N = NEAR_N, cell = NEAR / N, out = new Float32Array(N * N * 2), best = new Float32Array(N * N).fill(1e9), reach = 26;
  for (let i = 0; i < N * N; i++) out[i * 2] = 60;
  const bridge = 4;
  for (let i = 0; i < n - 1; i++) {
    const x0 = c.x[i], z0 = c.z[i], dx = c.x[i + 1] - x0, dz = c.z[i + 1] - z0, l2 = dx * dx + dz * dz || 1, l = Math.sqrt(l2);
    const i0 = Math.max(0, Math.floor((x0 - reach + NEAR / 2) / cell)), i1 = Math.min(N - 1, Math.ceil((x0 + reach + NEAR / 2) / cell)), j0 = Math.max(0, Math.floor((z0 - reach + NEAR / 2) / cell)), j1 = Math.min(N - 1, Math.ceil((z0 + reach + NEAR / 2) / cell));
    const onBridge = (c.flags[i] & bridge) !== 0;
    for (let j = j0; j <= j1; j++) for (let k = i0; k <= i1; k++) {
      const px = (k + 0.5) * cell - NEAR / 2 - x0, pz = (j + 0.5) * cell - NEAR / 2 - z0, t0 = (px * dx + pz * dz) / l2;
      if (t0 < -0.6 || t0 > 1.6) continue;
      const t = sat(t0), ex = px - dx * t, ez = pz - dz * t, dist = Math.hypot(ex, ez), q = j * N + k; if (dist >= best[q]) continue;
      best[q] = dist;
      const d = (px * -dz + pz * dx) / l, right = d > 0, hw = right ? c.hwr[i] : c.hwl[i], edge = Math.abs(d) - hw, y = c.y[i] + (c.y[i + 1] - c.y[i]) * t - d * Math.tan(c.bank[i]);
      const plane = edge > 0 ? y - Math.min(edge, BLEND) * 0.05 : y;
      out[q * 2] = onBridge ? (edge < 1.3 ? 7 : Math.max(edge, 7 + 1 / 64)) : edge;          // the ground under the bridge knows nothing of the road; exactly 7 says that the deck lies right above it, see PLANT in grass.ts
      out[q * 2 + 1] = clamp(plane - near[q], -6, 6);
    }
  }
  return out;
}

export type { TrackData };
