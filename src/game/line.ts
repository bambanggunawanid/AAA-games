/** The quick way down: a line with little curvature inside the part of the road riders use, and the speed it holds without sliding.
 *  Computed from the road itself, so rivals and the speed warning always agree with the physics. */
import { clamp } from './math.ts';
import type { Road } from './track.ts';
import { G, T } from './tuning.ts';

export interface Line {
  d: Float64Array;       // offset per metre of road
  k: Float64Array;       // signed curvature of the line itself, 1/m, right positive
  v: Float64Array;       // fastest speed that holds it standing up, m/s, at most 40
}

const H = 4;             // node spacing of the solver, m
/** Pull toward the inside of bends: in a hairpin the shorter way round is worth as much as the wider arc. */
const SHORT = 2e-3;
const cache = new WeakMap<Road, Line>();

export function ridingLine(track: Road): Line {
  const known = cache.get(track); if (known) return known;
  const m = Math.floor(track.length / H) + 1, k = new Float64Array(m), lo = -0.25, hi = new Float64Array(m);
  for (let i = 0; i < m; i++) { k[i] = track.kappaAt(i * H); hi[i] = Math.min(2.75, track.halfWidth(i * H, 1) - 1.15); }
  const d = relax(k, lo, hi);
  const count = Math.floor(track.length) + 1, out: Line = { d: new Float64Array(count), k: new Float64Array(count), v: new Float64Array(count) };
  for (let s = 0; s < count; s++) {                 // uniform B-spline through the nodes: smooth to the second derivative
    const p = Math.min(s / H, m - 1), i = Math.min(p | 0, m - 2), f = p - i, a = d[Math.max(0, i - 1)], b = d[i], c = d[i + 1], q = d[Math.min(m - 1, i + 2)];
    out.d[s] = (a * (1 - f) ** 3 + b * (3 * f ** 3 - 6 * f * f + 4) + c * (-3 * f ** 3 + 3 * f * f + 3 * f + 1) + q * f ** 3) / 6;
    const road = track.kappaAt(s), second = (a * (1 - f) + b * (3 * f - 2) + c * (1 - 3 * f) + q * f) / (H * H);
    out.k[s] = road / (1 - road * out.d[s]) + second;
    const into = Math.sign(out.k[s]) * Math.tan(track.at(s).bank);
    out.v[s] = Math.min(40, Math.sqrt(G * (T.gripRoad + into) / Math.max(1e-4, Math.abs(out.k[s]))));
  }
  cache.set(track, out);
  return out;
}

/** Offsets between lo and hi with the least bending. An offset path curves by k + k^2 d + d'', so this is least squares with bounds:
 *  a five-band system, factored once, and the bounds enforced by alternating projections (ADMM). */
function relax(k: Float64Array, lo: number, hi: Float64Array): Float64Array {
  const n = k.length, h2 = 1 / (H * H), pull = 2e-7, rho = 4e-5;
  const a0 = new Float64Array(n), a1 = new Float64Array(n), a2 = new Float64Array(n), b = new Float64Array(n);      // bands: diagonal, next, next but one
  for (let i = 0; i < n; i++) { a0[i] = pull + rho; b[i] = pull * 1.3 + SHORT * k[i]; }
  for (let j = 1; j < n - 1; j++) {
    const own = k[j] * k[j] - 2 * h2;
    a0[j - 1] += h2 * h2; a0[j] += own * own; a0[j + 1] += h2 * h2; a1[j - 1] += h2 * own; a1[j] += h2 * own; a2[j - 1] += h2 * h2;
    b[j - 1] -= h2 * k[j]; b[j] -= own * k[j]; b[j + 1] -= h2 * k[j];
  }
  for (let i = 0; i < n; i++) {                      // LDL^T in place
    if (i > 1) { a0[i] -= a2[i - 2] * a2[i - 2] * a0[i - 2]; }
    if (i > 0) { a0[i] -= a1[i - 1] * a1[i - 1] * a0[i - 1]; a1[i] -= i < n - 1 ? a2[i - 1] * a1[i - 1] * a0[i - 1] : 0; }
    a1[i] /= a0[i]; a2[i] /= a0[i];
  }
  const d = new Float64Array(n).fill(1.3), z = d.slice(), u = new Float64Array(n);
  for (let it = 0; it < 90; it++) {
    for (let i = 0; i < n; i++) d[i] = b[i] + rho * (z[i] - u[i]) - (i > 0 ? a1[i - 1] * d[i - 1] : 0) - (i > 1 ? a2[i - 2] * d[i - 2] : 0);
    for (let i = n - 1; i >= 0; i--) d[i] = d[i] / a0[i] - (i < n - 1 ? a1[i] * d[i + 1] : 0) - (i < n - 2 ? a2[i] * d[i + 2] : 0);
    for (let i = 0; i < n; i++) { z[i] = clamp(d[i] + u[i], lo, hi[i]); u[i] += d[i] - z[i]; }
  }
  return z;
}
