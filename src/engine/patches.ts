/** Which pieces of the land the light way draws, and how finely. Squares of eight by eight quads; one is cut into four only while its own few corners would miss the land by more than about a pixel.
 *  So flat fields and far slopes take few triangles, cut banks and ridges against the sky many. How far a square misses the land is worked out once from the heights, while the game loads.
 *  A square changes places with its four children without a jump: while the lens comes nearer they grow out of its shape. Cracks between neighbours of different sizes are closed by a narrow
 *  skirt on the sides that face the lens. No clock and no graphics card in here. */
import { FAR, FAR_N, type Land, NEAR, NEAR_N } from './land.ts';

/** Metres and quads along one side of the smallest square; squares up to the whole world; how many levels exist in the inner land only, whose heights are finer. */
export const LEAF = 8, QUADS = 8, LEVELS = 12, INNER = 5;
/** Between these shares of the distance at which a square is cut its children grow out of its shape. A square is cut at least that much farther away than any of its children, or two changes would overlap and one would be seen. */
export const GROW = 0.7, GROWN = 0.97;
/** How far a skirt hangs down, in metres: at the lens, and more for each metre of distance. */
export const SKIRT = [0.25, 0.015] as const;
/** Height that nobody can see through the water. */
const DEEP = -14, UNIT = 16, GONE = -32768, S = NEAR / NEAR_N;

export interface Patches {
  /** Four numbers for each square, near ones first: x, z, size, and how far it has already taken the shape of the next larger one. */ readonly list: Float32Array; readonly count: number;
  /** `reach`: metres of distance for each metre by which a square misses the land, that is pixels of a radian over the pixels that are allowed. */ select(eye: ArrayLike<number>, planes: Float32Array, reach: number): void;
  /** Whether any of the sea can be in the picture that the last call was about. */ water(): boolean;
  /** Says of a square whether anything of it can be seen from where the lens is. */ seen: ((x: number, z: number, size: number) => boolean) | null;
  /** Bytes it keeps. */ readonly bytes: number;
}

/** The surface that all corners lie on, as `heightAt` in terrain.ts has it, two metres apart where that is between four heights of the map: smooth there, and lowered where the road lies above it.
 *  `slack`: by how much, which is also how much a corner may be too high without coming through the road. */
export function corners(land: Pick<Land, 'near' | 'far' | 'road'>): { row(j: number, into: Float32Array, slack: Float32Array, at: number): void; outer(x: number, z: number): number } {
  const { near: H, far, road } = land, N = NEAR_N, V = new Float32Array(N), w = new Float64Array(4);
  /** Weights of a cubic B-spline around a corner; at the edge of the map it stops, as in the shader. */
  const weigh = (i: number): number => { const u = Math.min(Math.max(i - 0.5, 2), N - 4), k = Math.floor(u), f = u - k, g = 1 - f; w[0] = g * g * g / 6; w[1] = (4 - 6 * f * f + 3 * f * f * f) / 6; w[2] = (4 - 6 * g * g + 3 * g * g * g) / 6; w[3] = f * f * f / 6; return k - 1; };
  /** The outer land lies straight between its heights, 32 m apart. */
  const outer = (x: number, z: number): number => { const u = Math.min(Math.max((x / FAR + 0.5) * FAR_N - 0.5, 0), FAR_N - 1.001), v = Math.min(Math.max((z / FAR + 0.5) * FAR_N - 0.5, 0), FAR_N - 1.001), i = u | 0, j = v | 0, p = u - i, q = v - j, k = j * FAR_N + i; return (far[k] * (1 - p) + far[k + 1] * p) * (1 - q) + (far[k + FAR_N] * (1 - p) + far[k + FAR_N + 1] * p) * q; };
  const down = (o: number, a: number, b: number, c: number, d: number): void => { const p = o + N, q = p + N, r = q + N; for (let i = 0; i < N; i++) V[i] = H[o + i] * a + H[p + i] * b + H[q + i] * c + H[r + i] * d; }, across = (into: Float32Array, at: number): void => { for (let i = 3; i < N - 3; i++) into[at + i] = (V[i - 2] + V[i + 1]) * (1 / 48) + (V[i - 1] + V[i]) * (23 / 48); };
  return {
    outer,
    row(j, into, slack, at) {
      slack.fill(0, at, at + N + 1); const edge = (i: number) => { into[at + i] = outer(i * S - NEAR / 2, j * S - NEAR / 2); }; if (j < 1 || j >= N) { for (let i = 0; i <= N; i++) edge(i); return; }           // the edge belongs to the outer land already
      const o = weigh(j) * N; down(o, w[0], w[1], w[2], w[3]);
      edge(0); edge(N); for (const i of [1, 2, N - 3, N - 2, N - 1]) { const k = weigh(i); into[at + i] = V[k] * w[0] + V[k + 1] * w[1] + V[k + 2] * w[2] + V[k + 3] * w[3]; } across(into, at);
      // four corners at a time are far from the road when the ground between them is
      const r0 = (j - 1) * N * 2, r1 = r0 + N * 2; for (let g = 1; g < N; g += 4) { if (road[r0 + Math.min(N - 1, g + 1) * 2] > 18) continue; for (let i = g, last = Math.min(N, g + 4); i < last; i++) { const k = (i - 1) * 2, e = (road[r0 + k] + road[r0 + k + 2] + road[r1 + k] + road[r1 + k + 2]) / 4; if (e >= 6.3) continue; const t = Math.max(0, (e - 4.6) / 1.7), low = 0.45 * (1 - t * t * (3 - 2 * t)); into[at + i] -= low; slack[at + i] = low; } }
    },
  };
}

export function createPatches(land: Pick<Land, 'near' | 'far' | 'road'>): Patches {
  const wide: number[] = [], half: number[] = [], at: number[] = []; let total = 0; for (let l = 0; l <= LEVELS; l++) { const R = l < INNER ? NEAR : FAR; half.push(R / 2); wide.push(R / (LEAF << l)); at.push(total); total += wide[l] ** 2; }
  /** Lowest and highest point of a square in steps of 6 cm, and how far it misses the land, in millimetres. */
  const LOW = new Int16Array(total), HIGH = new Int16Array(total), MISS = new Uint16Array(total);
  survey();

  /** Root of the mean square of what the quads of a square miss of the corners between their own ones. `o`: first corner, `s`: from one of its own corners to the next, `by`: only every so many-th is looked at. */
  function miss(C: Float32Array, K: Float32Array | null, row: number, o: number, s: number, by: number): number {
    let sum = 0, n = 0; const down = s * row; for (let b = 0; b < QUADS; b++) for (let a = 0; a < QUADS; a++) {
      const k = o + (b * row + a) * s, h = C[k], x = C[k + s], z = C[k + down], xz = C[k + down + s]; for (let v = 0; v < s; v += by) for (let u = v ? 0 : by; u < s; u += by) {
        const p = u / s, q = v / s, own = q > p ? h + (z - h) * q + (xz - z) * p : h + (x - h) * p + (xz - x) * q, i = k + v * row + u, c = C[i], d = own - c; n++; if (c < -6 && own < -4) continue;
        const low = K ? K[i] : 0, e = low > 0.03 ? (d > low ? (d - low) * 2 : 0) : d; sum += e * e;                 // below the road it may be as deep as it likes, but it must not come through
      }
    } return Math.sqrt(sum / Math.max(1, n));
  }
  /** One of the smallest squares: how high it lies, and whether the road hides all of it. */
  function level0(C: Float32Array, K: Float32Array, o: number, row: number, q: number): void {
    let lo = C[o], hi = lo; for (let b = 0; b < 5; b++) { const k = o + b * row; for (let i = k; i < k + 5; i++) { const h = C[i]; if (h < lo) lo = h; else if (h > hi) hi = h; } } LOW[q] = Math.floor((lo - 0.4) * UNIT); HIGH[q] = Math.ceil((hi + 0.4) * UNIT);
    if (K[o + 2 * row + 2] < 0.44) return; for (let b = 0; b < 5; b++) for (let i = o + b * row; i <= o + b * row + 4; i++) if (K[i] < 0.44) return;
    // not where the road begins or ends: there the land goes on beside it
    const j = Math.floor(q / wide[0]) * 4, i = q % wide[0] * 4; for (let b = Math.max(0, j - 2); b < Math.min(NEAR_N, j + 6); b++) for (let a = Math.max(0, i - 2); a < Math.min(NEAR_N, i + 6); a++) if (land.road[(b * NEAR_N + a) * 2] >= 9) return; HIGH[q] = GONE;
  }
  /** What the surface bends between two corners of quads that are two metres wide, against those of one metre. */
  function bend(C: Float32Array, K: Float32Array, o: number, row: number, from: number): number {
    let sum = 0; for (let b = 0; b < 8; b++) for (let k = o + b * row + from, end = o + b * row + 8; k < end; k++) { const h = C[k] * 2; if (h < -12 || K[k] > 0.03) continue; const x = C[k - 1] + C[k + 1] - h, z = C[k - row] + C[k + row] - h, d = C[k - row - 1] + C[k + row + 1] - h; sum += x * x + z * z + d * d; } return Math.sqrt(sum / 64) / 16;
  }
  function survey(): void {
    const { row, outer } = corners(land), N = NEAR_N + 1, B = 64, C = new Float32Array((B + 3) * N), K = new Float32Array((B + 3) * N), M = NEAR_N / 4 + 1, mid = new Float32Array(M * M), O = FAR_N + 1, out = new Float32Array(O * O);
    const put = (l: number, i: number, j: number, m: number) => { MISS[at[l] + j * wide[l] + i] = Math.min(65535, Math.round(m * 1000)); }, span = (q: number, lo: number, hi: number) => { LOW[q] = Math.floor(lo * UNIT); HIGH[q] = Math.ceil(hi * UNIT); };
    /** Which pieces of 128 m lie within half a kilometre of the road. Elsewhere the lens hardly ever comes, and the smallest squares are guessed from the larger ones: half as long misses a quarter. */
    const many = NEAR_N / B, close = new Uint8Array(many * many), R = land.road; for (let j = 4; j < NEAR_N; j += 8) for (let i = 4; i < NEAR_N; i += 8) if (R[(j * NEAR_N + i) * 2] < 20) { const a = i / B | 0, b = j / B | 0; if (!close[b * many + a] || close[b * many + a] === 2) { close[b * many + a] = 1; for (let v = Math.max(0, b - 4); v < Math.min(many, b + 5); v++) for (let u = Math.max(0, a - 4); u < Math.min(many, a + 5); u++) close[v * many + u] ||= 2; } }
    // the inner land in strips of 128 m, one row more on each side
    for (let t = 0; t < NEAR_N / B; t++) {
      for (let j = -1; j <= B + 1; j++) row(Math.min(NEAR_N, Math.max(0, t * B + j)), C, K, (j + 1) * N);
      for (let j = 0; j < B; j += 4) for (let i = 0; i < NEAR_N; i += 4) level0(C, K, (j + 1) * N + i, N, (t * B + j) / 4 * wide[0] + i / 4);
      for (let j = 0; j <= B; j += 4) for (let i = 0; i < N; i += 4) mid[(t * B + j) / 4 * M + i / 4] = C[(j + 1) * N + i];
      for (let j = 0; j < B / 8; j++) for (let i = 0; i < wide[1]; i++) if (close[t * many + (i >> 3)]) put(1, i, t * B / 8 + j, bend(C, K, (j * 8 + 1) * N + i * 8, N, i ? 0 : 1));
      for (let l = 2; l < INNER; l++) { const s = 1 << l - 1, w = QUADS * s; for (let j = 0; j < B / w; j++) for (let i = 0; i < wide[l]; i++) if (l > 2 || close[t * many + (i * w / B | 0)]) put(l, i, t * B / w + j, miss(C, K, N, (j * w + 1) * N + i * w, s, Math.max(1, s >> 1))); }
      for (let l = 2; l > 0; l--) for (let j = 0; j < B >> l + 2; j++) for (let i = 0; i < wide[l]; i++) if (!close[t * many + (i << l + 2 >> 6)]) { const J = t * (B >> l + 2) + j; put(l, i, J, MISS[at[l + 1] + (J >> 1) * wide[l + 1] + (i >> 1)] / 4000); }
    }
    // the outer land, and inside of it the inner one as its corners there have it
    const a0 = (FAR - NEAR) / 64, a1 = a0 + NEAR / 32; for (let j = 0; j < O; j++) for (let i = 0; i < O; i++) out[j * O + i] = i > a0 && i < a1 && j > a0 && j < a1 ? mid[(j - a0) * 4 * M + (i - a0) * 4] : outer(i * 32 - FAR / 2, j * 32 - FAR / 2);
    for (let l = INNER; l <= LEVELS; l++) {
      const n = wide[l], s = 1 << l - INNER, first = (FAR - NEAR) / 2 / (LEAF << l), own = NEAR / (LEAF << l); for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
        if (own >= 2 && i >= first && j >= first && i < first + own && j < first + own) { put(l, i, j, miss(mid, null, M, ((j - first) * M + i - first) * s * 4 * QUADS, s * 4, Math.max(1, s))); continue; }
        if (l === INNER) { let lo = 1e9, hi = -1e9; for (let b = 0; b <= QUADS; b++) for (let a = 0; a <= QUADS; a++) { const h = out[(j * QUADS + b) * O + i * QUADS + a]; if (h < lo) lo = h; if (h > hi) hi = h; } span(at[l] + j * n + i, lo - 1, hi + 1); } else put(l, i, j, miss(out, null, O, (j * O + i) * s * QUADS, s, Math.max(1, s >> 2)));
      }
    }
    // what is true of a square is true of the ones around it: at least as high and low, and cut well before its children are
    for (let l = 1; l <= LEVELS; l++) for (let j = 0; j < wide[l]; j++) for (let i = 0; i < wide[l]; i++) {
      const q = at[l] + j * wide[l] + i, c = child(l, i, j); if (c < 0) continue; const w = wide[l - 1]; let lo = 32767, hi = GONE, m = 0; for (const k of [c, c + 1, c + w, c + w + 1]) { lo = Math.min(lo, LOW[k]); hi = Math.max(hi, HIGH[k]); m = Math.max(m, MISS[k]); }
      LOW[q] = lo; HIGH[q] = hi; MISS[q] = Math.min(65535, Math.max(MISS[q], Math.ceil(m / GROW)));
    }
  }
  /** Number of the first of its four children; -1 where there are none. */
  function child(l: number, i: number, j: number): number { if (l !== INNER) return at[l - 1] + j * 2 * wide[l - 1] + i * 2; const o = (FAR - NEAR) / 2 / (LEAF << INNER), n = NEAR / (LEAF << INNER); return i < o || j < o || i >= o + n || j >= o + n ? -1 : at[l - 1] + (j - o) * 2 * wide[l - 1] + (i - o) * 2; }

  let list = new Float32Array(4096), count = 0, V: Float32Array, ex = 0, ey = 0, ez = 0, reach = 1; const TURN = (FAR - NEAR) / (LEAF << INNER), o: Patches = {
    get list() { return list; }, get count() { return count; }, water: () => sea(LEVELS, 0, 0), seen: null, bytes: LOW.byteLength * 3,
    select(eye, planes, r) { ex = eye[0]; ey = eye[1]; ez = eye[2]; V = planes; reach = r / 1000; count = 0; visit(LEVELS, 0, 0, 0, 63); },
  };
  /** `m`: how far it has the shape of the square around it; `open`: planes of the picture's edges that may still cut it. */
  function visit(l: number, i: number, j: number, m: number, open: number): void {
    const q = at[l] + j * wide[l] + i, top = HIGH[q] / UNIT, low = LOW[q] / UNIT; if (top < DEEP) return; const size = LEAF << l, x = i * size - half[l], z = j * size - half[l];
    for (let p = 0, bit = 1; p < 24; p += 4, bit <<= 1) {
      if (!(open & bit)) continue; const a = V[p], b = V[p + 1], c = V[p + 2], w = V[p + 3]; if (a * (a > 0 ? x + size : x) + b * (b > 0 ? top : low) + c * (c > 0 ? z + size : z) + w < 0) return;
      if (a * (a > 0 ? x : x + size) + b * (b > 0 ? low : top) + c * (c > 0 ? z : z + size) + w >= 0) open &= ~bit;
    }
    if (o.seen && !o.seen(x, z, size)) return;
    const dx = Math.max(x - ex, 0, ex - x - size), dy = Math.max(low - ey, 0, ey - top), dz = Math.max(z - ez, 0, ez - z - size), far = MISS[q] * reach, d2 = dx * dx + dy * dy + dz * dz;
    if (l && d2 < far * far) {
      const t = Math.min(1, Math.max(0, (Math.sqrt(d2) / far - GROW) / (GROWN - GROW))), k = t * t * (3 - 2 * t), shift = l === INNER ? TURN : 0, a = i * 2 - shift, b = j * 2 - shift, p = ex > x + size / 2 ? 1 : 0, r = ez > z + size / 2 ? 1 : 0;        // the nearest one first, the one across last
      visit(l - 1, a + p, b + r, k, open); visit(l - 1, a + 1 - p, b + r, k, open); visit(l - 1, a + p, b + 1 - r, k, open); visit(l - 1, a + 1 - p, b + 1 - r, k, open); return;
    }
    if (count * 4 + 4 > list.length) { const more = new Float32Array(list.length * 2); more.set(list); list = more; } const n = count++ * 4; list[n] = x; list[n + 1] = z; list[n + 2] = size; list[n + 3] = m;
  }
  /** Goes only into squares that reach down to the water, and asks for a flat piece at its height. */
  function sea(l: number, i: number, j: number): boolean {
    const q = at[l] + j * wide[l] + i; if (HIGH[q] === GONE || LOW[q] > UNIT / 2) return false; const size = LEAF << l, x = i * size - half[l], z = j * size - half[l];
    for (let p = 0; p < 24; p += 4) { const a = V[p], b = V[p + 1], c = V[p + 2]; if (a * (a > 0 ? x + size : x) + Math.abs(b) * 0.6 + c * (c > 0 ? z + size : z) + V[p + 3] < 0) return false; } if (o.seen && !o.seen(x, z, size)) return false;
    if (HIGH[q] < UNIT / 2 || !l || child(l, i, j) < 0) return true; const shift = l === INNER ? TURN : 0, a = i * 2 - shift, b = j * 2 - shift; return sea(l - 1, a, b) || sea(l - 1, a + 1, b) || sea(l - 1, a, b + 1) || sea(l - 1, a + 1, b + 1);
  }
  return o;
}
