import type { Ground, Track, TrackData, TrackSample } from './types.ts';
import { TrackFlag } from './types.ts';
import { clamp, lerp, smooth } from './math.ts';

/** Road corridor beside the asphalt, docs/CONTRACTS.md section 2. Distances from the asphalt edge. */
export const SHOULDER = 2.2, BLEND = 6, SHOULDER_FALL = 0.05;
/** Metres from the asphalt edge to the face of the guard rails, there and where they close up to the bridge, and to the end posts and kerb of the bridge. The world is built to
 *  RAIL + 4 cm; in the tightest bends the straight segments come that much closer. */
export const RAIL = 1.06, RAIL_AT_BRIDGE = 0.46, PARAPET = 0.86;

export interface RoadPos { s: number; d: number }
/** What createTrack really returns: the contract plus variants that do not allocate, for the inner loops. */
export interface Road extends Track {
  projectTo(x: number, z: number, hint: number, out: RoadPos): RoadPos;
  /** Asphalt half width on the side of d, at s. */
  halfWidth(s: number, d: number): number;
  /** Curvature in plan alone, cheaper than a full sample. */
  kappaAt(s: number): number;
  /** Curvature of the long profile, 1/m: negative over a crest, positive in a dip. */
  crestAt(s: number): number;
  flagsAt(s: number): number;
}

/** Metres beyond the asphalt at which rail or parapet stands at s. */
export function fenceAt(track: Track, s: number, bridge: boolean): number {
  const { s0, s1 } = track.data.bridge; return bridge ? PARAPET : s1 > s0 ? lerp(RAIL_AT_BRIDGE, RAIL, smooth(0, 9, Math.max(s0 - s, s - s1))) : RAIL;
}
/** Height of whatever is under (x, z), which is (s, d) on the road. Beyond the shoulder the land already meets the road; the short ease hides what little is left. */
export function heightAt(track: Road, ground: Ground, x: number, z: number, s: number, d: number, bridge: boolean): number {
  const over = Math.abs(d) - track.halfWidth(s, d);
  if (over <= (bridge ? PARAPET + 0.5 : SHOULDER)) return track.surfaceY(s, d);
  const land = ground.height(x, z), ease = bridge ? 1 : smooth(SHOULDER, SHOULDER + 1, over);
  return ease === 1 ? land : lerp(track.surfaceY(s, d), land, ease);
}

/** Callers may hand over anything that fulfils the contract; inside src/game we want the variants that do not allocate. */
export const asRoad = (track: Track): Road => ('projectTo' in track ? track as Road : createTrack(track.data));

export const newSample = (): TrackSample => ({
  x: 0, y: 0, z: 0, tx: 0, ty: 0, tz: 1, rx: -1, ry: 0, rz: 0, nx: 0, ny: 1, nz: 0,
  hwl: 0, hwr: 0, bank: 0, line: 0, vmax: 0, flags: 0, kappa: 0, grade: 0,
});

export function createTrack(data: TrackData): Road {
  const n = data.count, step = data.step, inv = 1 / step, length = (n - 1) * step, c = data.cols;
  const f64 = (a: number[]) => Float64Array.from(a);
  const X = f64(c.x), Y = f64(c.y), Z = f64(c.z), BANK = f64(c.bank), LINE = f64(c.line);
  const HWL = f64(c.hwl), HWR = f64(c.hwr), VMAX = f64(c.vmax), FLAGS = Int32Array.from(c.flags);

  // Central differences per sample: with cubic Hermite pieces this makes every curve C1 and passes through the data.
  const slopes = (a: Float64Array) => {
    const m = new Float64Array(n);
    for (let i = 1; i < n - 1; i++) m[i] = (a[i + 1] - a[i - 1]) / 2;
    m[0] = a[1] - a[0]; m[n - 1] = a[n - 1] - a[n - 2];
    return m;
  };
  const MX = slopes(X), MY = slopes(Y), MZ = slopes(Z), MB = slopes(BANK), ML = slopes(LINE);
  const KAPPA = curvature(MX, MZ, n, step), MK = slopes(KAPPA), CREST = slopes(blur(MY, 2 / step)).map(v => v * inv * inv);

  const sections = data.sections.map((q, index) => ({ index, name: q.name, s0: q.s0 }));
  const nowhere = { index: -1, name: '' };

  let i = 0, f = 0;                                                        // set by locate(), read by the helpers below
  const locate = (s: number) => { const u = clamp(s, 0, length) * inv; i = Math.min(u | 0, n - 2); f = u - i; };
  const cubic = (a: Float64Array, m: Float64Array) => {
    const p = a[i], q = a[i + 1], r = q - p, b = m[i], e = m[i + 1];
    return p + f * (b + f * (3 * r - 2 * b - e + f * (b + e - 2 * r)));
  };
  const cubicSlope = (a: Float64Array, m: Float64Array) => {
    const r = a[i + 1] - a[i], b = m[i], e = m[i + 1];
    return b + f * (2 * (3 * r - 2 * b - e) + 3 * f * (b + e - 2 * r));
  };
  const linear = (a: Float64Array) => a[i] + (a[i + 1] - a[i]) * f;

  function at(s: number, o: TrackSample = newSample()): TrackSample {
    locate(s);
    o.x = cubic(X, MX); o.y = cubic(Y, MY); o.z = cubic(Z, MZ);
    let tx = cubicSlope(X, MX), ty = cubicSlope(Y, MY), tz = cubicSlope(Z, MZ);
    const l = 1 / Math.sqrt(tx * tx + ty * ty + tz * tz); tx *= l; ty *= l; tz *= l;
    o.tx = tx; o.ty = ty; o.tz = tz; o.grade = ty;
    const p = 1 / Math.sqrt(tx * tx + tz * tz), hx = -tz * p, hz = tx * p;                 // right, level
    const ux = -hz * ty, uy = hz * tx - hx * tz, uz = hx * ty;                             // right x tangent: normal without bank
    const bank = cubic(BANK, MB), cb = Math.cos(bank), sb = Math.sin(bank);
    o.rx = cb * hx - sb * ux; o.ry = -sb * uy; o.rz = cb * hz - sb * uz;
    o.nx = cb * ux + sb * hx; o.ny = cb * uy; o.nz = cb * uz + sb * hz;
    o.bank = bank; o.line = cubic(LINE, ML); o.vmax = linear(VMAX); o.hwl = linear(HWL); o.hwr = linear(HWR);
    o.flags = FLAGS[f < 0.5 ? i : i + 1]; o.kappa = cubic(KAPPA, MK);
    return o;
  }

  const dist2 = (k: number, x: number, z: number) => { const dx = x - X[k], dz = z - Z[k]; return dx * dx + dz * dz; };
  /** Walks downhill on the distance from sample k, first in strides, then sample by sample. */
  function descend(k: number, x: number, z: number, stride: number): number {
    let best = dist2(k, x, z);
    for (; stride >= 1; stride >>= 1) {
      for (;;) {
        const a = k >= stride ? dist2(k - stride, x, z) : Infinity, b = k + stride < n ? dist2(k + stride, x, z) : Infinity;
        if (a < best && a <= b) { k -= stride; best = a; } else if (b < best) { k += stride; best = b; } else break;
      }
    }
    return k;
  }

  function projectTo(x: number, z: number, hint: number, out: RoadPos): RoadPos {
    let k = clamp(Math.round(hint * inv), 0, n - 1);
    k = descend(k, x, z, dist2(k, x, z) < 400 ? 2 : 32);
    const near = dist2(k, x, z);
    if (near > 14 * 14) {                       // passes are 34 m apart, so this may be the wrong one: scan the whole road coarsely
      let g = k, best = near * 0.5;             // prefer the hinted pass unless another one is clearly closer
      for (let j = 0; j < n; j += 8) { const q = dist2(j, x, z); if (q < best) { best = q; g = j; } }
      if (g !== k) k = descend(g, x, z, 4);
    }
    let u = k, dx = 0, dz = 0, ex = 0, ez = 0;
    for (let it = 0; it < 4; it++) {            // Newton on (point - road(u)) . road'(u) = 0
      locate(u * step);
      ex = x - cubic(X, MX); ez = z - cubic(Z, MZ); dx = cubicSlope(X, MX); dz = cubicSlope(Z, MZ);
      if (it === 3) break;
      const l2 = dx * dx + dz * dz, bend = (KAPPA[i] + (KAPPA[i + 1] - KAPPA[i]) * f) * step;
      const side = (ez * dx - ex * dz);         // offset times |road'|
      u = clamp(u + clamp((ex * dx + ez * dz) / Math.max(l2 - bend * side, 0.25 * l2), -1, 1), 0, n - 1);
    }
    out.s = u * step; out.d = (ez * dx - ex * dz) / Math.sqrt(dx * dx + dz * dz);
    return out;
  }

  function surfaceY(s: number, d: number): number {
    locate(s);
    const plane = cubic(Y, MY) - d * Math.tan(cubic(BANK, MB)), over = Math.abs(d) - (d < 0 ? linear(HWL) : linear(HWR));
    // the bank goes on across the shoulder, as the engine meshes it; the deck of the bridge has no shoulder
    return over <= 0 || FLAGS[f < 0.5 ? i : i + 1] & TrackFlag.Bridge ? plane : plane - Math.min(over, BLEND) * SHOULDER_FALL;
  }

  return {
    data, length, start: data.start, finish: data.finish, at, projectTo, surfaceY,
    project: (x, z, hint) => projectTo(x, z, hint, { s: 0, d: 0 }),
    halfWidth(s, d) { locate(s); return d < 0 ? linear(HWL) : linear(HWR); },
    kappaAt(s) { locate(s); return cubic(KAPPA, MK); },
    crestAt(s) { locate(s); return linear(CREST); },
    flagsAt(s) { locate(s); return FLAGS[f < 0.5 ? i : i + 1]; },
    sectionAt(s) {
      let r = sections[0] ?? nowhere;
      for (const q of sections) if (q.s0 <= s) r = q; else break;
      return r;
    },
  };
}

/** Gaussian filter, sigma in samples. Past the ends the last value goes on. */
function blur(a: Float64Array, sigma: number): Float64Array {
  const n = a.length, r = Math.ceil(3 * sigma), out = new Float64Array(n);
  const w = Array.from({ length: 2 * r + 1 }, (_, j) => Math.exp(-0.5 * ((j - r) / sigma) ** 2)), total = w.reduce((p, q) => p + q);
  for (let i = 0; i < n; i++) {
    let v = 0;
    for (let j = -r; j <= r; j++) v += w[j + r] * a[Math.max(0, Math.min(n - 1, i + j))];
    out[i] = v / total;
  }
  return out;
}

/** Signed plan curvature. Positions come in whole millimetres, so the heading is smoothed (sigma 3 m) before it is differentiated. */
function curvature(mx: Float64Array, mz: Float64Array, n: number, step: number): Float64Array {
  const yaw = new Float64Array(n), k = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const a = Math.atan2(mx[i], mz[i]);
    yaw[i] = i ? a - 2 * Math.PI * Math.round((a - yaw[i - 1]) / (2 * Math.PI)) : a;
  }
  const sm = blur(yaw, 3 / step);
  for (let i = 0; i < n; i++) {
    const a = Math.max(0, i - 1), b = Math.min(n - 1, i + 1);
    k[i] = -(sm[b] - sm[a]) / ((b - a) * step * Math.hypot(mx[i], mz[i]) / step);         // right turns lower the yaw
  }
  return k;
}

export const has = (flags: number, f: keyof typeof TrackFlag) => (flags & TrackFlag[f]) !== 0;
