/** Grass without compute shaders. The rules are those of PLANT in grass.ts, down to the same random numbers, so the same tufts stand in the same places. But the shader
 *  asks every place again in every picture; here a tile of eight by eight places is planted once, when it comes near, and stays in a table on the card. In each
 *  picture only short lists of numbers are made, one for each species and level; whole tiles at a time wherever nothing divides them.
 *  Each of four rings has places twice as far apart as the one inside it. How far a tuft has faded out at the edge of its ring, the vertex shader sees by itself.
 *  No clock and no graphics card in here. */
import { BLEND, NEAR, NEAR_N, SHOULDER } from '../land.ts';

export interface Fields { /** Heights and the road, see land.ts. */ near: Float32Array; road: Float32Array; /** control.png and light.png, RGBA. */ control: Uint8Array; light: Uint8Array; /** Smooth noise, see surface.ts. */ noise: Uint8Array }
export interface Look { eye: ArrayLike<number>; planes: Float32Array; /** Shadow boxes, null where none is drawn now. */ boxes: readonly (Float32Array | null)[]; /** Metres between the places of the finest ring, reach of all grass, distances where the first two levels end, reach of the shadows. */ spacing: number; far: number; lod0: number; lod1: number; cast: number; /** Whether any grass within these borders can be seen, see sight.ts. */ sight?: { grass(x0: number, z0: number, x1: number, z1: number): boolean } | null }

export const RINGS = 4, SIDE = 8, KINDS = 8;
const GRID = 16, HALF = 48, PER = SIDE * SIDE, TILES = RINGS * GRID * GRID, MAPS = 1024, F = Math.fround;
/** Numbers of a plant: place, size | turn, tint, lean of the ground (each two or three small numbers in one), distance where it fades out (0: it stays). */
export const PLANT = 8, PLANTS = TILES * PER;
/** Lists of a species: three levels, and what throws shadows into each of the two boxes. */
export const PARTS = 5;

const mix = (a: number, b: number, t: number) => a + (b - a) * t, sat = (x: number) => (x < 0 ? 0 : x > 1 ? 1 : x), step = (a: number, b: number, x: number) => { const t = sat((x - a) / (b - a)); return t * t * (3 - 2 * t); }, fract = (x: number) => F(x - Math.floor(x));
/** Fractions on their way from one function to the next. Passed on, returned or kept in an outer variable each of them would be an object of its own, thousands in every picture. */
const R = new Float64Array(20), X = 0, Z = 1, H0 = 2, H1 = 3, WA = 4, WB = 5, NX = 6, NZ = 7, HEIGHT = 8, NOISE = 9;
/** The smooth noises a place asks for: how large, from where, which of the two. */
const NOISES = [[3.7, 11, 1], [90, 0, 1], [13, 40, 1], [9, 70, 0], [21, 5, 0], [34, 30, 0]] as const, ASK = new Float64Array(NOISES.flat());
const K1 = F(0.1031), K2 = F(0.1030), K3 = F(0.0973), K = F(33.33);
/** hash22 and hash21 of wgsl/common.ts, with the rounding of the graphics card. */
function hash22(): void { let a = fract(F(R[H0] * K1)), b = fract(F(R[H1] * K2)), c = fract(F(R[H0] * K3)); const d = F(F(F(a * F(b + K)) + F(b * F(c + K))) + F(c * F(a + K))); a = F(a + d); b = F(b + d); c = F(c + d); R[H0] = fract(F(F(a + b) * c)); R[H1] = fract(F(F(a + c) * b)); }
function hash21(): void { let a = fract(F(R[H0] * K1)), b = fract(F(R[H1] * K1)), c = a; const d = F(F(F(a * F(b + K)) + F(b * F(c + K))) + F(c * F(a + K))); a = F(a + d); b = F(b + d); c = F(c + d); R[H0] = fract(F(F(a + b) * c)); }
/** A number from 0 to 1 in a byte, and one from -1 to 1 in twelve bits. */
const byte = (v: number) => Math.floor(sat(v) * 255 + 0.5), fine = (v: number) => Math.round((Math.min(1, Math.max(-1, v)) * 0.5 + 0.5) * 4095);

export interface Meadow {
  readonly plants: Float32Array;
  /** Tiles that have been planted since they were last asked for. */ readonly fresh: number[];
  /** Goes over all tiles around the eye. `may` says whether there is time to plant another one. */
  update(o: Look, may: () => boolean): void;
  /** Numbers of plants, list after list; where the list of species * 5 + part begins, and how long it is. */ readonly ids: Uint32Array; readonly used: number; readonly start: Uint32Array; readonly count: Uint32Array;
  /** Tiles that should be seen and are not planted yet. */ readonly missing: number;
}

export function createMeadow(f: Fields): Meadow {
  const plants = new Float32Array(PLANTS * PLANT), sway = new Float32Array(PLANTS), tx = new Int32Array(TILES).fill(1 << 30), tz = new Int32Array(TILES), low = new Float32Array(TILES), high = new Float32Array(TILES), first = new Uint8Array(TILES * (KINDS + 1)), fresh: number[] = [];
  const lists = Array.from({ length: KINDS * PARTS }, () => new Uint32Array(256)), len = new Uint32Array(KINDS * PARTS), start = new Uint32Array(KINDS * PARTS), count = new Uint32Array(KINDS * PARTS); let ids = new Uint32Array(8192), used = 0, spacing = 0, missing = 0;
  const room = (l: number, more: number) => { const a = lists[l]; if (len[l] + more <= a.length) return a; const b = new Uint32Array((len[l] + more) * 2); b.set(a); return lists[l] = b; }, put = (l: number, id: number) => { room(l, 1)[len[l]] = id; len[l]++; };

  /** Smooth noise number `q` at the place in hand, as the card reads it: between four texels of a picture that repeats every 64 units. */
  function noise(q: number): void {
    const c = ASK[q * 3 + 2], u = (R[X] / ASK[q * 3] + ASK[q * 3 + 1]) * 8 - 0.5, v = (R[Z] / ASK[q * 3] + ASK[q * 3 + 1]) * 8 - 0.5, i = Math.floor(u), j = Math.floor(v), a = u - i, b = v - j, i0 = i & 511, i1 = (i + 1) & 511, j0 = (j & 511) * 512, j1 = ((j + 1) & 511) * 512, N = f.noise;
    R[NOISE + q] = ((N[(j0 + i0) * 2 + c] * (1 - a) + N[(j0 + i1) * 2 + c] * a) * (1 - b) + (N[(j1 + i0) * 2 + c] * (1 - a) + N[(j1 + i1) * 2 + c] * a) * b) / 255;
  }
  /** Which texels of a map the place in hand lies between. */
  let i0 = 0, i1 = 0, j0 = 0, j1 = 0; const aim = (n: number) => { const u = (R[X] / NEAR + 0.5) * n - 0.5, v = (R[Z] / NEAR + 0.5) * n - 0.5, i = Math.floor(u), j = Math.floor(v); R[WA] = u - i; R[WB] = v - j; i0 = Math.max(0, i); i1 = Math.min(n - 1, i + 1); j0 = Math.max(0, j) * n; j1 = Math.min(n - 1, j + 1) * n; };
  const map = (a: Float32Array | Uint8Array, by: number, c: number) => (a[(j0 + i0) * by + c] * (1 - R[WA]) + a[(j0 + i1) * by + c] * R[WA]) * (1 - R[WB]) + (a[(j1 + i0) * by + c] * (1 - R[WA]) + a[(j1 + i1) * by + c] * R[WA]) * R[WB];
  /** hSmooth of terrain.ts. */
  function height(): void {
    const H = f.near, u = Math.min(Math.max((R[X] / NEAR + 0.5) * NEAR_N - 0.5, 2), NEAR_N - 4), v = Math.min(Math.max((R[Z] / NEAR + 0.5) * NEAR_N - 0.5, 2), NEAR_N - 4), i = Math.floor(u), j = Math.floor(v), a = u - i, b = v - j, p = 1 - a, q = 1 - b;
    const a0 = p * p * p / 6, a1 = (4 - 6 * a * a + 3 * a * a * a) / 6, a2 = (4 - 6 * p * p + 3 * p * p * p) / 6, a3 = a * a * a / 6, b0 = q * q * q / 6, b1 = (4 - 6 * b * b + 3 * b * b * b) / 6, b2 = (4 - 6 * q * q + 3 * q * q * q) / 6, b3 = b * b * b / 6, o = (j - 1) * NEAR_N + i - 1, r = o + NEAR_N, s = r + NEAR_N, t = s + NEAR_N;
    R[HEIGHT] = (H[o] * a0 + H[o + 1] * a1 + H[o + 2] * a2 + H[o + 3] * a3) * b0 + (H[r] * a0 + H[r + 1] * a1 + H[r + 2] * a2 + H[r + 3] * a3) * b1 + (H[s] * a0 + H[s + 1] * a1 + H[s + 2] * a2 + H[s + 3] * a3) * b2 + (H[t] * a0 + H[t + 1] * a1 + H[t + 2] * a2 + H[t + 3] * a3) * b3;
  }
  /** Level parts of the ground's normal, between four texels of the map that terrain.ts makes of the heights. */
  function slope(): void {
    const H = f.near, N = NEAR_N, y = NEAR / NEAR_N * 8; R[NX] = R[NZ] = 0;
    for (let q = 0; q < 4; q++) {
      const k = (q < 2 ? j0 : j1) + (q & 1 ? i1 : i0), i = k % N, l = i > 0 ? -1 : 0, r = i < N - 1 ? 1 : 0, u = k >= N ? -N : 0, d = k < N * (N - 1) ? N : 0, a = H[k + u + l], b = H[k + u + r], c = H[k + d + l], e = H[k + d + r];
      const x = (H[k + l] - H[k + r]) * 2 + a - b + c - e, z = (H[k + u] - H[k + d]) * 2 + a - c + b - e, s = (q & 1 ? R[WA] : 1 - R[WA]) * (q < 2 ? 1 - R[WB] : R[WB]) / Math.sqrt(x * x + y * y + z * z); R[NX] += x * s; R[NZ] += z * s;
    }
  }

  /* ---------- planting ---------- */
  const kindOf = new Uint8Array(PER), row = new Float32Array(PER * PLANT), swing = new Float32Array(PER);
  function plant(t: number, ring: number, ti: number, tj: number): void {
    const by = 1 << ring, s = spacing, wide = 1.1 * Math.min(by, 2), reach = s * by * (HALF - 2), grown = 1 + 0.2 * Math.max(ring - 1, 0); let n = 0, lo = 1e9, hi = -1e9;
    for (let q = 0; q < PER; q++) {
      const gx = ti * SIDE + (q & (SIDE - 1)), gz = tj * SIDE + (q >> 3), cx = gx * by, cz = gz * by; R[H0] = cx + 0.5; R[H1] = cz + 0.5; hash22(); const a0 = R[H0], a1 = R[H1], x = (cx + (a0 - 0.5) * wide) * s, z = (cz + (a1 - 0.5) * wide) * s; if (Math.max(Math.abs(x), Math.abs(z)) >= NEAR * 0.5 - 1.5) continue;
      R[X] = x; R[Z] = z; aim(NEAR_N); const edge = map(f.road, 2, 0); if (edge < 0.12) continue; { const r = f.road, low = (k: number) => r[k * 2] === 7 && r[k * 2 + 1] < 2.5; if (low(j0 + i0) || low(j0 + i1) || low(j1 + i0) || low(j1 + i1)) continue; } const lift = map(f.road, 2, 1), verge = step(0.1, 2.6, edge);
      aim(MAPS); const g0 = map(f.control, 4, 0) / 255, g1 = map(f.control, 4, 1) / 255, g3 = map(f.control, 4, 3) / 255, sand = map(f.light, 4, 2) / 255, damp = map(f.light, 4, 3) / 255; noise(0);
      const density = g0 * (0.55 + 0.75 * step(0.25, 0.6, R[NOISE])) * (1 - 0.85 * g3) * (1 - 0.6 * g1) * (1 - sand) * mix(0.34, 1, verge); R[H0] = F(F(cx * F(1.7)) + F(91.3)); R[H1] = F(F(cz * F(1.7)) + F(91.3)); hash22(); const b0 = R[H0], b1 = R[H1]; if (b0 > density * 1.25) continue;
      height(); let y = R[HEIGHT]; if (edge < BLEND) y += lift * (1 - step(SHOULDER, BLEND, edge)); if (y < 1.6) continue;
      aim(NEAR_N); slope(); const nx = R[NX], nz = R[NZ], ny = Math.sqrt(Math.max(0.05, 1 - nx * nx - nz * nz)); if (ny < 0.62) continue; for (let k = 1; k < 6; k++) noise(k);
      const big = R[NOISE + 1], mid = R[NOISE + 2], drift = R[NOISE + 3] + (b1 - 0.5) * 0.55; let kind = drift > 0.68 ? 2 : drift > 0.42 ? 1 : 0; if (verge < 0.75 + (a0 - 0.5) * 0.6 || density < 0.32) kind = 3;
      const bloom = R[NOISE + 4], which = R[NOISE + 5]; R[H0] = F(F(cx * F(3.1)) + 7); R[H1] = F(F(cz * F(3.1)) + 7); hash21(); const spot = R[H0]; if (bloom > 0.66 && spot < (bloom - 0.62) * 2.1) kind = which < 0.42 ? 4 : which > 0.58 ? 6 : 5; else if (spot > 0.985) kind = 7;
      const o = n * PLANT, straw = mix(0.80, 1.18, big) * mix(0.88, 1.12, mid) * mix(0.88, 1.12, b1) * 0.5, green = kind < 4 ? damp * 0.7 : 0, turn = a0 * 6.2832, L = Math.abs(nx) + ny + Math.abs(nz); let ox = nx / L, oy = ny / L; if (nz < 0) { const m = (1 - Math.abs(oy)) * (ox >= 0 ? 1 : -1); oy = 1 - Math.abs(ox); ox = m; }
      row[o] = x; row[o + 1] = y -= 0.035; row[o + 2] = z; row[o + 3] = mix(0.72, 1.28, a1) * mix(0.78, 1.16, big) * mix(0.62, 1, verge) * grown;
      row[o + 4] = fine(Math.cos(turn)) + 4096 * fine(Math.sin(turn)); row[o + 5] = byte(straw * mix(1.05, 0.98, a0) * mix(1, 0.74, green)) + 256 * byte(straw * mix(0.94, 1, a0)) + 65536 * byte(straw * mix(0.80, 1.02, a0) * mix(1, 0.60, green)); row[o + 6] = fine(ox) + 4096 * fine(oy); row[o + 7] = (gx & 1) === 0 && (gz & 1) === 0 ? 0 : reach;
      kindOf[n] = kind; swing[n++] = mix(0.9, 1.1, b0); if (y < lo) lo = y; if (y > hi) hi = y;
    }
    // sorted by species, so that a tile gives each list one piece
    let at = 0; for (let k = 0; k < KINDS; k++) { first[t * (KINDS + 1) + k] = at; for (let i = 0; i < n; i++) if (kindOf[i] === k) { const o = (t * PER + at) * PLANT; for (let c = 0; c < PLANT; c++) plants[o + c] = row[i * PLANT + c]; sway[t * PER + at++] = swing[i]; } } first[t * (KINDS + 1) + KINDS] = at;
    tx[t] = ti; tz[t] = tj; low[t] = lo; high[t] = hi; fresh.push(t);
  }

  /* ---------- choosing ---------- */
  /** Half the size of each shadow box in its own units, with room for a tuft that sways. */
  const wide0 = new Float64Array(2), wide1 = new Float64Array(2), unit0 = new Float64Array(2), unit1 = new Float64Array(2);
  /** Of a tile: inner and outer border of its ring, its nearest and farthest point, its middle, half of its diagonal. */
  const D = new Float64Array(7);
  function choose(o: Look, t: number, inside: boolean, seen: boolean): void {
    const inner = D[0], reach = D[1], near = D[2], wide = D[3], mx = D[4], mz = D[5], half = D[6], ex = o.eye[0], ey = o.eye[1], ez = o.eye[2], base = t * PER, fk = t * (KINDS + 1), lo = low[t], hi = high[t], dy0 = Math.max(lo - ey, ey - hi, 0), dy1 = Math.max(Math.abs(lo - ey), Math.abs(hi - ey)), close = Math.sqrt(near * near + dy0 * dy0), away = Math.sqrt(wide * wide + dy1 * dy1);
    let cast = 0; if (close < o.cast) for (let b = 0; b < 2; b++) { const m = o.boxes[b], my = (lo + hi) / 2, r = half + (hi - lo) / 2; if (m && Math.abs(m[0] * mx + m[4] * my + m[8] * mz + m[12]) <= wide0[b] + r * unit0[b] && Math.abs(m[1] * mx + m[5] * my + m[9] * mz + m[13]) <= wide1[b] + r * unit1[b]) cast |= 1 << b; }
    if (!seen && !cast) return;
    if (inside && !cast && near >= inner && wide < reach) { // nothing divides this tile
      const l = close * 0.9 >= o.lod1 ? 2 : close * 0.9 >= o.lod0 && away * 1.1 < o.lod1 ? 1 : away * 1.1 < o.lod0 ? 0 : -1; if (l >= 0) { for (let k = 0; k < KINDS; k++) { const i0 = first[fk + k], i1 = first[fk + k + 1]; if (i1 > i0) { const q = k * PARTS + l, a = room(q, i1 - i0); let m = len[q]; for (let i = i0; i < i1; i++) a[m++] = base + i; len[q] = m; } } return; }
    }
    const P = plants, V = o.planes, r2 = reach * reach, i2 = inner * inner, c2 = o.cast * o.cast; for (let k = 0; k < KINDS; k++) for (let i = first[fk + k], end = first[fk + k + 1]; i < end; i++) {
      const id = base + i, q = id * PLANT, x = P[q], y = P[q + 1], z = P[q + 2], dx = x - ex, dy = y - ey, dz = z - ez, flat = dx * dx + dz * dz; if (flat >= r2 || flat < i2) continue; const d2 = flat + dy * dy;
      if (cast && d2 < c2 && k !== 3) for (let b = 0; b < 2; b++) { if (!(cast & 1 << b)) continue; const m = o.boxes[b]!; if (Math.abs(m[0] * x + m[4] * y + m[8] * z + m[12]) <= wide0[b] && Math.abs(m[1] * x + m[5] * y + m[9] * z + m[13]) <= wide1[b]) put(k * PARTS + 3 + b, id); }
      if (!seen) continue; if (!inside) { const r = -P[q + 3] - 1.6; let on = true; for (let p = 0; p < 24; p += 4) if (V[p] * x + V[p + 1] * (y + 0.4) + V[p + 2] * z + V[p + 3] < r) { on = false; break; } if (!on) continue; }
      const j = Math.sqrt(d2) * sway[id]; put(k * PARTS + (j < o.lod0 ? 0 : j < o.lod1 ? 1 : 2), id);
    }
  }
  /** 0 outside of the picture, 1 partly in it, 2 inside; with some room for the size of a tuft, and because the lists may serve for two pictures. */
  function within(V: Float32Array, x0: number, y0: number, z0: number, x1: number, y1: number, z1: number): number {
    let all = 2; for (let p = 0; p < 24; p += 4) { const a = V[p], b = V[p + 1], c = V[p + 2], w = V[p + 3]; if (a * (a > 0 ? x1 : x0) + b * (b > 0 ? y1 : y0) + c * (c > 0 ? z1 : z0) + w < -3.7) return 0; if (a * (a > 0 ? x0 : x1) + b * (b > 0 ? y0 : y1) + c * (c > 0 ? z0 : z1) + w < -1.6) all = 1; } return all;
  }
  const cell = (v: number) => Math.min(NEAR_N - 1, Math.max(0, Math.floor((v / NEAR + 0.5) * NEAR_N)));
  /** All tiles around the eye. `rest`: what is neither seen nor throws a shadow is planted too, for later. */
  function walk(o: Look, may: () => boolean, rest: boolean): void {
    const ex = o.eye[0], ez = o.eye[2];
    for (let ring = 0; ring < RINGS; ring++) {
      const place = spacing * (1 << ring), reach = Math.min(place * (HALF - 2), o.far), inner = ring ? place * (HALF - 2) / 2 : 0; if (inner >= o.far) return; const tile = place * SIDE, room = 0.55 * Math.min(1 << ring, 2) * spacing;
      for (let tj = Math.floor((ez - reach - room) / tile), jn = Math.floor((ez + reach + room) / tile); tj <= jn; tj++) for (let ti = Math.floor((ex - reach - room) / tile), n = Math.floor((ex + reach + room) / tile); ti <= n; ti++) {
        const x0 = ti * tile - room, z0 = tj * tile - room, x1 = x0 + tile - place + 2 * room, z1 = z0 + tile - place + 2 * room, ax = Math.max(x0 - ex, ex - x1, 0), az = Math.max(z0 - ez, ez - z1, 0), bx = Math.max(ex - x0, x1 - ex), bz = Math.max(ez - z0, z1 - ez), near = Math.sqrt(ax * ax + az * az), wide = Math.sqrt(bx * bx + bz * bz); if (near >= reach || wide < inner) continue;
        const t = ring * GRID * GRID + (tj & (GRID - 1)) * GRID + (ti & (GRID - 1)), there = tx[t] === ti && tz[t] === tj; if (rest) { if (!there) { if (!may()) return; plant(t, ring, ti, tj); } continue; }
        // how high a tile lies is not known before it is planted: the land under its middle, and some room
        let lo = 0, hi = 0; if (there) { if (!first[t * (KINDS + 1) + KINDS]) continue; lo = low[t] - 0.3; hi = high[t] + 1.6; } else { const h = f.near[cell((z0 + z1) / 2) * NEAR_N + cell((x0 + x1) / 2)]; lo = h - tile; hi = h + tile; }
        let seen = within(o.planes, x0, lo, z0, x1, hi, z1); if (seen && o.sight && !o.sight.grass(x0, z0, x1, z1)) seen = 0; if (!seen && near >= o.cast) continue;
        if (!there) { if (!may()) { missing++; continue; } plant(t, ring, ti, tj); if (!first[t * (KINDS + 1) + KINDS]) continue; }
        D[0] = inner; D[1] = reach; D[2] = near; D[3] = wide; D[4] = (x0 + x1) / 2; D[5] = (z0 + z1) / 2; D[6] = (x1 - x0) * 0.7072; choose(o, t, seen === 2, seen > 0);
      }
    }
  }
  return {
    plants, fresh, start, count, get ids() { return ids; }, get used() { return used; }, get missing() { return missing; },
    update(o, may) {
      if (o.spacing !== spacing) { spacing = o.spacing; tx.fill(1 << 30); }                                  // another picture quality: everything anew
      for (let b = 0; b < 2; b++) { const m = o.boxes[b]; if (!m) continue; unit0[b] = Math.hypot(m[0], m[4], m[8]); unit1[b] = Math.hypot(m[1], m[5], m[9]); wide0[b] = 1 + 1.6 * unit0[b]; wide1[b] = 1 + 1.6 * unit1[b]; }
      len.fill(0); used = missing = 0; walk(o, may, false);
      for (let l = 0; l < KINDS * PARTS; l++) { const m = count[l] = len[l], a = lists[l]; if (!m) continue; if (used + m > ids.length) { const more = new Uint32Array((used + m) * 2); more.set(ids); ids = more; } start[l] = used; for (let i = 0; i < m; i++) ids[used + i] = a[i]; used += m; }
      walk(o, may, true);
    },
  };
}
