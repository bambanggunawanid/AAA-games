/** Bakes what can be seen from where on the road: for every 16 m of it, which of all things, which squares of land and grass, which pieces of road and whether the sea, from any place
 *  where the lens can be there and in any direction. Read by src/engine/sight.ts; the game does not even look at the rest.
 *    node tools/bake-sight.mjs [--for 50]        writes public/assets/world/sight.png. In all some four minutes on two threads (DK_THREADS). With --for it stops after so many seconds
 *                                                and goes on from there when it is called again; what is done lies in .cache/sight
 *    node tools/bake-sight.mjs --check           says whether the file still fits the world and its models. If not, bake it again
 *
 *  Only land hides. It is a map of heights, so from a higher place never less is seen than from a lower one: of all lenses above a spot only the highest one is asked. From each of them rays go out over the
 *  land and remember the steepest slope so far; whatever reaches above that is seen. What the rays find is the lowest height that can be seen at each place (`FIELDS`), and things, land, road and grass are
 *  held against it. The table may say too much but never too little, so everything is rounded that way:
 *  - land hides as it is drawn (terrain.ts), not as it is: far away its corners are few and hills lie lower. `UNDER` and `drawn` say what is counted on: corners as in the light way, and half as many;
 *  - a ray stands for all lines close to it, to the next ray and to the next lens: the land is worn down by as much as they are apart (`worn`);
 *  - things are taken with their real tops, a little higher and wider for the wind. */
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, readdirSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import sharp from 'sharp';
import { FAR, FAR_N, NEAR, NEAR_N, loadLand } from '../src/engine/land.ts';
import { LONG, MEADOW, PAD, ROOMS, SECTORS, pieces, places, sumOf } from '../src/engine/sight.ts';
import { createTrack } from '../src/game/track.ts';
import { openGlb } from './pack-models.mjs';

/** Raise it when the way of baking changes, so that --check asks for a new file. */
const VERSION = 1;
/** Metres that the land is counted lower, and that all else is counted higher and wider; rays around a lens (half as many up to `FEW` metres); metres between the lenses of each room. */
const UNDER = 0.3, OVER = 0.3, WIDE = 0.3, RAYS = 1024, FEW = 90, GRIDS = [2, 4];
/** From this distance on land may be drawn with corners 1, 2, 4 ... m apart: patches of 32 * 2^l m begin at 1.35 times their size (`terrain` in quality.ts), they ease into the next level from 1.44 times that on, and
 *  a line downhill is up to a fifth longer than on the map. `HALF`: half as many corners as today are allowed for. */
export const SPLIT = 1.35, QUADS = 32, HALF = 1; const from = l => 32 * SPLIT * 1.44 / 2 * 2 ** l / 1.2;
const NEAR_LEVELS = 8, FAR_LEVELS = 12;
/** So high the largest tuft of grass stands above the ground: 1.09 m, times the most that grass.ts makes of it. */
const BLADE = 2.6;

const share = (A, n) => new A(new SharedArrayBuffer(n * A.BYTES_PER_ELEMENT)), smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
const read = (a, n, u, v) => { u = u < 0 ? 0 : u > n - 1.001 ? n - 1.001 : u; v = v < 0 ? 0 : v > n - 1.001 ? n - 1.001 : v; const i = u | 0, j = v | 0, p = u - i, q = v - j, k = j * n + i; return (a[k] * (1 - p) + a[k + 1] * p) * (1 - q) + (a[k + n] * (1 - p) + a[k + n + 1] * p) * q; };
const halves = (a, n, many) => { const out = [a]; for (let m = 1; m < many; m++, n >>= 1) { const s = out[m - 1], q = n >> 1, b = new Float32Array(q * q); for (let j = 0; j < q; j++) for (let i = 0; i < q; i++) { const k = (j * n + i) * 2; b[j * q + i] = (s[k] + s[k + 1] + s[k + n] + s[k + n + 1]) / 4; } out.push(b); } return out; };

/* ---------- the world ---------- */

/** All that the table depends on, and a print of it. */
export async function world(root) {
  const at = p => join(root, 'public/assets', p), hash = createHash('sha256').update(`${VERSION} ${JSON.stringify([ROOMS, LONG, PAD, MEADOW, SECTORS, UNDER, OVER, WIDE, BLADE, RAYS, FEW, GRIDS, SPLIT, QUADS, HALF, GAP])}`), take = p => { const b = readFileSync(at(p)); hash.update(b); return b; };
  const got = new Map(['world/height.png', 'world/far_height.png', 'world/world.json', 'world/track.json', 'world/instances.json', 'world/dress.json', 'world/crowd.json'].map(p => [p, take(p)]));
  const files = { bytes: async p => { const b = got.get(p); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); }, json: async p => JSON.parse(got.get(p).toString('utf8')) };
  const track = createTrack(await files.json('world/track.json')), land = await loadLand(files, track), lists = await Promise.all(['instances', 'dress', 'crowd'].map(n => files.json(`world/${n}.json`)));
  // of the models only their shape counts, not their pictures
  const need = new Set(lists.flatMap(l => l.types)), shapes = new Map(); for (const f of readdirSync(at('models')).filter(f => f.endsWith('.glb')).sort()) {
    let g = null; const head = readFileSync(at(`models/${f}`)), j = JSON.parse(head.subarray(20, 20 + head.readUInt32LE(12)).toString('utf8'));
    for (const n of j.nodes) { const m = /^(.+?)_LOD\d$/.exec(n.name ?? ''); if (!m || n.mesh === undefined || !need.has(m[1])) continue; g ??= openGlb(head); let s = shapes.get(m[1]); if (!s) shapes.set(m[1], s = []); for (const p of j.meshes[n.mesh].primitives) { const t = triangles(g, p); hash.update(m[1]).update(new Uint8Array(t.buffer)); s.push(t); } }
  }
  return { track, land, lists, shapes, print: hash.digest('hex').slice(0, 16) };
}
function triangles({ j, bin }, p) {
  const values = i => { const a = j.accessors[i], v = j.bufferViews[a.bufferView], o = bin.byteOffset + (v.byteOffset ?? 0) + (a.byteOffset ?? 0), size = { SCALAR: 1, VEC3: 3 }[a.type], A = { 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array }[a.componentType], w = size * A.BYTES_PER_ELEMENT, st = v.byteStride || w, d = new A(a.count * size), b = Buffer.from(d.buffer); for (let k = 0; k < a.count; k++) Buffer.from(bin.buffer, o + k * st, w).copy(b, k * w); return d; };
  const P = values(p.attributes.POSITION), I = p.indices === undefined ? Uint32Array.from({ length: P.length / 3 }, (_, i) => i) : values(p.indices), out = new Float32Array(I.length * 3); for (let k = 0; k < I.length; k++) for (let a = 0; a < 3; a++) out[k * 3 + a] = P[I[k] * 3 + a]; return out;
}

/* ---------- the land as it is drawn ---------- */

/** Goes from fine to coarse: `each(level, low, high)` gets the lowest and the highest ground that any level up to this one draws in the middle of each texel. */
function drawn(land, near, each) {
  const N = near ? NEAR_N : FAR_N, size = near ? NEAR : FAR, cell = size / N, H = land.near, road = land.road, far = halves(land.far, FAR_N, 7), close = near ? halves(land.near, NEAR_N, 8) : null, low = new Float32Array(N * N).fill(1e9), high = new Float32Array(N * N).fill(-1e9);
  const edge = near ? Float32Array.from({ length: N * N }, (_, i) => road[i * 2]) : null, hFar = (x, z, m) => read(far[m], FAR_N >> m, (x / FAR + 0.5) * (FAR_N >> m) - 0.5, (z / FAR + 0.5) * (FAR_N >> m) - 0.5);
  /** hSmooth of terrain.ts. */
  const soft = (x, z) => {
    const u = Math.min(Math.max((x / NEAR + 0.5) * NEAR_N - 0.5, 2), NEAR_N - 4), v = Math.min(Math.max((z / NEAR + 0.5) * NEAR_N - 0.5, 2), NEAR_N - 4), i = Math.floor(u), j = Math.floor(v), a = u - i, b = v - j, p = 1 - a, q = 1 - b, o = (j - 1) * NEAR_N + i - 1, r = o + NEAR_N, s = r + NEAR_N, t = s + NEAR_N;
    const a0 = p * p * p / 6, a1 = (4 - 6 * a * a + 3 * a * a * a) / 6, a2 = (4 - 6 * p * p + 3 * p * p * p) / 6, a3 = a * a * a / 6, b0 = q * q * q / 6, b1 = (4 - 6 * b * b + 3 * b * b * b) / 6, b2 = (4 - 6 * q * q + 3 * q * q * q) / 6, b3 = b * b * b / 6;
    return (H[o] * a0 + H[o + 1] * a1 + H[o + 2] * a2 + H[o + 3] * a3) * b0 + (H[r] * a0 + H[r + 1] * a1 + H[r + 2] * a2 + H[r + 3] * a3) * b1 + (H[s] * a0 + H[s + 1] * a1 + H[s + 2] * a2 + H[s + 3] * a3) * b2 + (H[t] * a0 + H[t + 1] * a1 + H[t + 2] * a2 + H[t + 3] * a3) * b3;
  };
  for (let l = 0; l < (near ? NEAR_LEVELS : FAR_LEVELS); l++) {
    const s = 2 ** l; if (!near && s < cell) { if (l === 4) for (let i = 0; i < N * N; i++) low[i] = high[i] = land.far[i]; continue; }
    // the heights that the corners take: from a map as coarse as they are, or, with half the corners, from one that is finer. -1: the smooth surface of the finest levels
    const maps = near ? [...(l <= 2 ? [-1] : []), ...(l >= 2 ? [l - 1] : []), ...(l >= 3 ? [l - 2] : [])] : [Math.min(5, l - 5), ...(l > 5 ? [Math.min(5, l - 6)] : [])], V = size / s + 1;
    for (const m of new Set(maps)) {
      const lo = new Float32Array(V * V), hi = new Float32Array(V * V); for (let j = 0, k = 0; j < V; j++) for (let i = 0; i < V; i++, k++) {
        const x = i * s - size / 2, z = j * s - size / 2, inside = near && Math.max(Math.abs(x), Math.abs(z)) < NEAR / 2 - 1.5, n = near && m > 0 ? NEAR_N >> m : NEAR_N, h = near ? (!inside ? hFar(x, z, 0) : m < 0 ? soft(x, z) : read(close[m], n, (x / NEAR + 0.5) * n - 0.5, (z / NEAR + 0.5) * n - 0.5)) : hFar(x, z, m);
        hi[k] = h; if (inside) { const r = read(edge, N, (x / NEAR + 0.5) * N - 0.5, (z / NEAR + 0.5) * N - 0.5); lo[k] = r < 9 ? h - 0.45 * (1 - smooth(4.6, 6.3, r)) - l * 0.25 * (1 - smooth(6, 9, r)) : h; } else lo[k] = h;                                  // it ducks under the road
      }
      // between the corners it is flat, on either side of one of the two diagonals
      for (let j = 0, o = 0; j < N; j++) for (let i = 0; i < N; i++, o++) {
        const u = (i + 0.5) * cell / s, v = (j + 0.5) * cell / s, a = Math.min(V - 2, Math.floor(u)), b = Math.min(V - 2, Math.floor(v)), p = u - a, q = v - b, k = b * V + a; let A = lo[k], B = lo[k + 1], C = lo[k + V], D = lo[k + V + 1];
        let one = p > q ? A + (B - A) * p + (D - B) * q : A + (D - C) * p + (C - A) * q, two = p + q < 1 ? A + (B - A) * p + (C - A) * q : D + (C - D) * (1 - p) + (B - D) * (1 - q); if (one < low[o]) low[o] = one; if (two < low[o]) low[o] = two;
        A = hi[k]; B = hi[k + 1]; C = hi[k + V]; D = hi[k + V + 1]; one = p > q ? A + (B - A) * p + (D - B) * q : A + (D - C) * p + (C - A) * q; two = p + q < 1 ? A + (B - A) * p + (C - A) * q : D + (C - D) * (1 - p) + (B - D) * (1 - q); if (one > high[o]) high[o] = one; if (two > high[o]) high[o] = two;
      }
    }
    each(l, low, high);
  }
}
/** The lowest ground within `r` metres of the middle of each texel, where `asked` says that a ray comes there. */
function worn(src, N, cell, r, asked = () => true) {
  const out = share(Float32Array, N * N), k = Math.floor(r / cell), full = [], at = [], w = []; for (let b = -k; b <= k; b++) for (let a = -k; a <= k; a++) if ((a || b) && Math.hypot(a, b) * cell <= r) full.push(b * N + a);
  for (let q = 0; q < 16; q++) { const u = Math.cos(q * Math.PI / 8) * r / cell, v = Math.sin(q * Math.PI / 8) * r / cell, i = Math.floor(u), j = Math.floor(v), p = u - i, t = v - j; at.push(j * N + i); w.push((1 - p) * (1 - t), p * (1 - t), (1 - p) * t, p * t); }
  const m = k + 2, F = Int32Array.from(full), n = F.length, A = Int32Array.from(at), W = Float64Array.from(w); for (let b = 0; b < N; b += 16) for (let a = 0; a < N; a += 16) { if (!asked(a, b)) { for (let j = b; j < b + 16; j++) out.fill(-1e9, j * N + a, j * N + a + 16); continue; } for (let j = b; j < b + 16; j++) for (let i = a; i < a + 16; i++) {
    const o = j * N + i; let h = src[o]; if (i < m || j < m || i >= N - m || j >= N - m) { for (let b = Math.max(0, j - k - 1); b <= Math.min(N - 1, j + k + 1); b++) for (let a = Math.max(0, i - k - 1); a <= Math.min(N - 1, i + k + 1); a++) h = Math.min(h, src[b * N + a]); out[o] = h - UNDER; continue; }
    for (let q = 0; q < n; q++) { const v = src[o + F[q]]; if (v < h) h = v; } for (let q = 0; q < 16; q++) { const e = o + A[q], v = src[e] * W[q * 4] + src[e + 1] * W[q * 4 + 1] + src[e + N] * W[q * 4 + 2] + src[e + N + 1] * W[q * 4 + 3]; if (v < h) h = v; } out[o] = h - UNDER;
  } }
  return out;
}

/* ---------- rays ---------- */

/** Places along a ray: how far away, half of the way to the next one, and which land hides there. */
const RAY = (() => { const d = [], h = [], b = []; for (let r = 1; r < 23200;) { const step = Math.max(1.25, r * 0.014); d.push(r); h.push(step / 2); b.push(Math.max(0, Math.min(FAR_LEVELS - 2, Math.floor(Math.log2(r / from(0)))))); r += step; } return { n: d.length, d: Float64Array.from(d), h: Float64Array.from(h), b: Uint8Array.from(b) }; })(), TURN = Math.PI / RAYS, FORK = RAY.d.findIndex(d => d > FEW), turnAt = j => (j < FORK ? 2 * TURN : TURN);
/** The lowest height that can be seen: maps with cells of 4, 8, 16, 32 and 64 m, each for the distances where a place of a ray stands for no more than that; and one of 512 m for the land beyond the near map. */
const FIELDS = [4, 8, 16, 32, 64].map(cell => ({ cell, n: NEAR / cell })), OUT = { cell: 512, n: FAR / 512 }, FIELD = Uint8Array.from(RAY.d, (d, j) => { const w = 2 * Math.hypot(RAY.h[j], d * turnAt(j)); let f = 0; while (f < 4 && FIELDS[f].cell < w) f++; return f; });
const SEA = 1.5;                                               // the highest wave

/** What all rays need, for all threads. */
export function terrain({ land, track }) {
  const near = [], far = [], tops = FIELDS.map(f => share(Float32Array, f.n * f.n).fill(-1e9)), wet = share(Uint8Array, NEAR_N * NEAR_N), wetFar = share(Uint8Array, FAR_N * FAR_N), outer = share(Float32Array, OUT.n * OUT.n).fill(-1e9), blades = share(Float32Array, FIELDS[0].n ** 2).fill(-1e9), bands = RAY.b[RAY.n - 1] + 1;
  // how far two neighbours among the rays are apart at most in each band of distance; and how far each square of 32 m is from the road
  const apart = Array(bands).fill(0), ends = Array(bands).fill(0); for (let j = 0; j < RAY.n; j++) { const b = RAY.b[j]; apart[b] = Math.max(apart[b], RAY.d[j] * turnAt(j)); ends[b] = RAY.d[j]; }
  const away = new Float32Array(128 * 128).fill(1e9); for (let s = 0; s <= track.length; s += 8) { const r = track.at(s); for (let k = 0; k < away.length; k++) away[k] = Math.min(away[k], Math.hypot((k & 127) * 32 - 2032 - r.x, (k >> 7) * 32 - 2032 - r.z)); }
  // the strip of the road covers the land beside it. Where it is far away it may be drawn with fewer corners and narrower: there only the asphalt and its shoulders count
  const cover = (a, l) => { const o = Float32Array.from(a); for (let i = 0; i < o.length; i++) { const e = land.road[i * 2]; if (e < (l > 2 ? 2 : 5.5)) o[i] = Math.max(o[i], land.near[i] + land.road[i * 2 + 1] * (1 - smooth(2.2, 6, e)) - (l > 2 ? 0.4 : 0.2)); } return o; };
  drawn(land, true, (l, low, high) => {
    let own = null; for (let b = 0; b < bands; b++) if (Math.min(NEAR_LEVELS - 1, b + HALF) === l && !(b > 0 && ends[b - 1] > 4600)) { own ??= cover(low, l); GRIDS.forEach((g, k) => { (near[k] ??= [])[b] = worn(own, NEAR_N, NEAR / NEAR_N, g * Math.SQRT1_2 + Math.min(4600 * TURN, apart[b]), (i, j) => away[(j >> 4) * 128 + (i >> 4)] < ends[b] + 60); }); }
    FIELDS.forEach((f, k) => { let far = 0; for (let j = 0; j < RAY.n; j++) if (FIELD[j] === k) far = j; if (Math.min(NEAR_LEVELS - 1, RAY.b[far] + HALF) === l) for (let j = 0, i = 0; j < NEAR_N; j++) for (let a = 0; a < NEAR_N; a++, i++) { const c = (j * 2 / f.cell | 0) * f.n + (a * 2 / f.cell | 0), h = high[i] + OVER; if (h > tops[k][c]) tops[k][c] = h; } });
    if (l === 1) for (let j = 0, i = 0; j < NEAR_N; j++) for (let a = 0; a < NEAR_N; a++, i++) { const c = (j >> 1) * FIELDS[0].n + (a >> 1); if (high[i] + BLADE > blades[c]) blades[c] = high[i] + BLADE; }
    if (l === NEAR_LEVELS - 1) for (let i = 0; i < wet.length; i++) wet[i] = low[i] < SEA ? 1 : 0;
  });
  drawn(land, false, (l, low, high) => {
    for (let b = 0; b < bands; b++) if (ends[b] > 700 && Math.min(FAR_LEVELS - 1, Math.max(5, b + HALF)) === l) far[b] = worn(low, FAR_N, FAR / FAR_N, 4 + apart[b]);
    if (l === FAR_LEVELS - 1) for (let j = 0, i = 0; j < FAR_N; j++) for (let a = 0; a < FAR_N; a++, i++) { const c = (j >> 4) * OUT.n + (a >> 4); if (high[i] + 1 > outer[c]) outer[c] = high[i] + 1; wetFar[i] = low[i] < SEA ? 1 : 0; }
  });
  return { near, far, tops, outer, wet, wetFar, blades };
}

/* ---------- what is looked for ---------- */

/** For each thing the cells of each map that it stands in, and how high it reaches there. */
export function targets({ lists, shapes, track, land }) {
  // points on the surface of each model, the highest one in every box of 0.4 x 1 x 0.4 m: what stands upright needs only the highest of each column, what leans or lies about all of them
  const cloud = new Map(); for (const [name, parts] of shapes) {
    const all = new Map(), put = (x, y, z) => { const v = ((Math.floor(x / 0.4) + 1024) * 2048 + Math.floor(z / 0.4) + 1024) * 512 + Math.floor(y) + 256, o = all.get(v); if (!o) all.set(v, [x, y, z]); else if (y > o[1]) { o[0] = x; o[1] = y; o[2] = z; } };
    for (const t of parts) for (let i = 0; i < t.length; i += 9) {
      const e = Math.max(Math.hypot(t[i + 3] - t[i], t[i + 4] - t[i + 1], t[i + 5] - t[i + 2]), Math.hypot(t[i + 6] - t[i], t[i + 7] - t[i + 1], t[i + 8] - t[i + 2]), Math.hypot(t[i + 6] - t[i + 3], t[i + 7] - t[i + 4], t[i + 8] - t[i + 5])), n = Math.max(1, Math.ceil(e / 0.5));
      for (let a = 0; a <= n; a++) for (let b = 0; a + b <= n; b++) { const p = a / n, q = b / n, r = 1 - p - q; put(t[i] * r + t[i + 3] * p + t[i + 6] * q, t[i + 1] * r + t[i + 4] * p + t[i + 7] * q, t[i + 2] * r + t[i + 5] * p + t[i + 8] * q); }
    }
    // wheels that turn sweep a circle around their hub
    if (/_rotor$/.test(name)) { let r = 0; for (const [x, y] of all.values()) r = Math.max(r, Math.hypot(x, y)); all.clear(); for (let x = -r; x <= r; x += 0.4) for (let y = -r; y <= r; y += 0.8) if (Math.hypot(x, y) <= r) put(x, y, 0); }
    const top = new Map(); for (const [v, p] of all) { const c = Math.floor(v / 512), o = top.get(c); if (!o || p[1] > o[1]) top.set(c, p); }
    let wide = 0; for (const p of all.values()) wide = Math.max(wide, Math.hypot(...p)); cloud.set(name, { top: Float64Array.from([...top.values()].flat()), all: Float64Array.from([...all.values()].flat()), wide, up: OVER + (/^fan_/.test(name) ? 0.6 : 0.2) });          // people hop and wave
  }
  const n = lists.reduce((a, l) => a + l.count, 0), first = FIELDS.map(() => share(Uint32Array, n + 1)), cells = FIELDS.map(() => []), high = FIELDS.map(() => []), grid = new Float32Array(128 * 128), own = FIELDS.map(() => new Map()); let i = 0;
  for (const l of lists) for (let k = 0; k < l.count; k++, i++) {
    const c = cloud.get(l.types[l.type[k]]); if (c) {
      const s = l.scale[k] / 1000, px = l.pos[k * 3] / 100 + NEAR / 2, py = l.pos[k * 3 + 1] / 100, pz = l.pos[k * 3 + 2] / 100 + NEAR / 2, w = Math.hypot(l.quat[k * 4], l.quat[k * 4 + 1], l.quat[k * 4 + 2], l.quat[k * 4 + 3]) || 1, qx = l.quat[k * 4] / w, qy = l.quat[k * 4 + 1] / w, qz = l.quat[k * 4 + 2] / w, qw = l.quat[k * 4 + 3] / w;
      // as wide as the wind bends it, and as a point stands for others in its box
      const P = 1 - 2 * (qx * qx + qz * qz) > 0.9995 ? c.top : c.all, side = WIDE + 0.7 * s, R = c.wide * s + side + 1, a0 = Math.floor((px - R) / 4), b0 = Math.floor((pz - R) / 4), m = Math.floor((px + R) / 4) - a0 + 1, h = Math.floor((pz + R) / 4) - b0 + 1; if (m * h > grid.length) throw new Error(`${l.types[l.type[k]]} is too large`); grid.fill(-1e9, 0, m * h);
      for (let q = 0; q < P.length; q += 3) {
        const x = P[q] * s, y = P[q + 1] * s, z = P[q + 2] * s, tx = 2 * (qy * z - qz * y), ty = 2 * (qz * x - qx * z), tz = 2 * (qx * y - qy * x), X = px + x + qw * tx + qy * tz - qz * ty, Y = py + y + qw * ty + qz * tx - qx * tz, Z = pz + z + qw * tz + qx * ty - qy * tx;
        const u0 = Math.floor((X - side) / 4) - a0, u1 = Math.floor((X + side) / 4) - a0, v0 = (Math.floor((Z - side) / 4) - b0) * m, v1 = (Math.floor((Z + side) / 4) - b0) * m; if (Y > grid[v0 + u0]) grid[v0 + u0] = Y; if (Y > grid[v0 + u1]) grid[v0 + u1] = Y; if (Y > grid[v1 + u0]) grid[v1 + u0] = Y; if (Y > grid[v1 + u1]) grid[v1 + u1] = Y;
      }
      for (let b = 0, q = 0; b < h; b++) for (let a = 0; a < m; a++, q++) if (grid[q] > -1e8) for (let f = 0; f < FIELDS.length; f++) { const u = Math.min(1023, Math.max(0, a0 + a)) >> f, v = Math.min(1023, Math.max(0, b0 + b)) >> f, at = v * FIELDS[f].n + u, y = grid[q] + c.up; if (!(own[f].get(at) >= y)) own[f].set(at, y); }
    }
    for (let f = 0; f < FIELDS.length; f++) { for (const [at, y] of own[f]) { cells[f].push(at); high[f].push(y); } own[f].clear(); first[f][i + 1] = cells[f].length; }
  }
  const flat = (A, a) => { const o = share(A, a.length); o.set(a); return o; };
  // the road in points a metre apart: its surface, and the room of whatever rides on it
  const strip = (wide, up, more, lies) => { const at = [], from_ = [0]; for (let p = 0; p < pieces(track.data.count); p++) { for (let s = Math.max(0, p * LONG - more); s <= Math.min(track.length, (p + 1) * LONG + more); s++) { const r = track.at(s), l = Math.hypot(r.tx, r.tz), a = -r.hwl - wide, b = r.hwr + wide, m = Math.ceil(b - a); for (let k = 0; k <= m; k++) { const d = a + (b - a) * k / m, x = r.x - r.tz / l * d, z = r.z + r.tx / l * d, y = track.surfaceY(s, Math.max(-r.hwl, Math.min(r.hwr, d))); at.push(x, z, (lies && (d < -r.hwl || d > r.hwr) ? Math.max(y, land.height(x, z)) : y) + up); } } from_.push(at.length / 3); } return { at: flat(Float32Array, at), first: flat(Uint32Array, from_) }; };
  return { n, first, cells: cells.map(c => flat(Uint32Array, c)), high: high.map(h => flat(Float32Array, h)), road: strip(6.8, OVER, 0, true), rides: strip(3, 3.4, 4, false) };
}

/* ---------- one state: a room of the lens and all that is seen from it ---------- */

/** Where the lens can be there: middles of cells of `GRID` metres, with the highest roof above each. */
export function lenses(track, state) {
  const GRID = GRIDS[Math.max(0, state.room)], got = new Map(), put = (x, z, y) => { const a = Math.floor(x / GRID), b = Math.floor(z / GRID), k = `${a} ${b}`, o = got.get(k); if (!o) got.set(k, [(a + 0.5) * GRID, (b + 0.5) * GRID, y]); else if (y > o[2]) o[2] = y; };
  if (state.box) { const [x0, z0, x1, z1, y] = state.box; for (let x = x0; x < x1 + 0.25; x += 0.25) for (let z = z0; z < z1 + 0.25; z += 0.25) put(Math.min(x, x1), Math.min(z, z1), y); }
  else for (let s = Math.max(0, state.s0); s <= Math.min(track.length, state.s1); s += 0.1) { const r = track.at(s), l = Math.hypot(r.tx, r.tz), m = Math.ceil((state.to - state.from) / 0.25); for (let k = 0; k <= m; k++) { const d = state.from + (state.to - state.from) * k / m; put(r.x - r.tz / l * d, r.z + r.tx / l * d, track.surfaceY(s, Math.max(-r.hwl, Math.min(r.hwr, d))) + state.high); } }
  return [...got.values()].map(([x, z, y]) => [x, z, y + 0.1]);
}

/** One thread's own maps and the work on them. */
export function searcher(track, T, G) {
  const F = FIELDS.map(f => new Float32Array(f.n * f.n)), out = new Float32Array(OUT.n * OUT.n), CX = new Float64Array(RAYS), CZ = new Float64Array(RAYS); for (let a = 0; a < RAYS; a++) { CX[a] = Math.cos((a + 0.5) * 2 * TURN); CZ[a] = Math.sin((a + 0.5) * 2 * TURN); }
  // the highest of everything around: beyond this slope a ray finds nothing more
  const peak = new Float32Array(128 * 128).fill(-1e9), rise = (x, z, y) => { const i = Math.floor((x + NEAR / 2) / 32), j = Math.floor((z + NEAR / 2) / 32); if (i >= 0 && j >= 0 && i < 128 && j < 128) { const k = j * 128 + i; if (y > peak[k]) peak[k] = y; } }; for (let c = 0; c < 128 * 128; c++) peak[c] = Math.max(T.tops[3][c], SEA);
  for (let c = 0; c < T.blades.length; c++) rise((c & 1023) * 4 - NEAR / 2 + 2, (c >> 10) * 4 - NEAR / 2 + 2, T.blades[c]); for (let i = 0; i < G.cells[3].length; i++) { const c = G.cells[3][i]; if (G.high[3][i] > peak[c]) peak[c] = G.high[3][i]; } for (const r of [G.road, G.rides]) for (let i = 0; i < r.at.length; i += 3) rise(r.at[i], r.at[i + 1], r.at[i + 2]);
  const wide = (a, n, k) => { const o = new Float32Array(n * n); for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) { let h = -1e9; for (let b = Math.max(0, j - k); b <= Math.min(n - 1, j + k); b++) for (let c = Math.max(0, i - k); c <= Math.min(n - 1, i + k); c++) if (a[b * n + c] > h) h = a[b * n + c]; o[j * n + i] = h; } return o; }, P = wide(peak, 128, 3), Q = wide(T.outer, OUT.n, 1), J = RAY.n, most = new Float32Array(RAYS * 1.5 * (J + 1)), sea = new Uint8Array(SECTORS);

  /** The steepest slope under which anything lies beyond each place of each ray. */
  function limits(x0, z0, y) {
    for (let a = 0; a < RAYS; a++) { let m = -SEA; for (let j = J - 1; j >= 0; j--) {
      const d = RAY.d[j], x = x0 + CX[a] * d, z = z0 + CZ[a] * d, ax = Math.max(Math.abs(x), Math.abs(z)); let h = SEA; if (ax < NEAR / 2) h = Math.max(h, P[(z + NEAR / 2 >> 5) * 128 + (x + NEAR / 2 >> 5)]); if (ax > NEAR / 2 - 400 && ax < FAR / 2) h = Math.max(h, Q[(z + FAR / 2 >> 9) * OUT.n + (x + FAR / 2 >> 9)]);
      const e = h - y, s = e > 0 ? e / Math.max(4, d - 96) : e / (d + 96); if (s > m || j === J - 1) m = Math.max(s, j === J - 1 ? 0 : m); most[a * (J + 1) + j] = m;
    } most[a * (J + 1) + J] = -1e9; }
    for (let b = 0; b < RAYS / 2; b++) for (let j = 0; j <= J; j++) most[(RAYS + b) * (J + 1) + j] = Math.max(most[b * 2 * (J + 1) + j], most[(b * 2 + 1) * (J + 1) + j]);
  }
  let steps = 0, end = 0, sees = false; const { d: D, h: HALFWAY, b: BAND } = RAY, X0 = NEAR / 2, X1 = FAR / 2;
  /** Goes along a ray over the near map from place `j` on until `to`, the border, or where nothing can be seen any more (then `end` is -1); gives the steepest slope so far. */
  function near(L, x0, z0, y, cx, cz, j, to, S, M, turn) {
    const ac = Math.abs(cx), as = Math.abs(cz), was = j; for (; j < to; j++) {
      const d = D[j], x = x0 + X0 + cx * d, z = z0 + X0 + cz * d, u = x * 0.5 - 0.5, v = z * 0.5 - 0.5; if (S > most[M + j]) { steps += j - was; end = -1; return S; } if (!(u >= 0.5 && v >= 0.5 && u < NEAR_N - 1.5 && v < NEAR_N - 1.5)) break;
      const hr = HALFWAY[j], V = y + S * (S >= 0 ? d - hr : d + hr); if (V < P[(z >> 5) * 128 + (x >> 5)]) {
        const ht = d * turn, f = FIELD[j], n = 1024 >> f, k = n / NEAR, A = F[f], ex = ac * hr + as * ht, ez = as * hr + ac * ht, i0 = (x - ex) * k | 0, i1 = (x + ex) * k | 0, j0 = ((z - ez) * k | 0) * n, j1 = ((z + ez) * k | 0) * n;
        if (V < A[j0 + i0]) A[j0 + i0] = V; if (i1 !== i0 && V < A[j0 + i1]) A[j0 + i1] = V; if (j1 !== j0) { if (V < A[j1 + i0]) A[j1 + i0] = V; if (i1 !== i0 && V < A[j1 + i1]) A[j1 + i1] = V; }
      }
      const iu = u | 0, iv = v | 0, p = u - iu, q = v - iv, o = iv * NEAR_N + iu, O = L[BAND[j]]; if (V < SEA && T.wet[o]) sees = true;
      const s = ((O[o] * (1 - p) + O[o + 1] * p) * (1 - q) + (O[o + NEAR_N] * (1 - p) + O[o + NEAR_N + 1] * p) * q - y) / d; if (s > S) S = s;
    }
    steps += j - was; end = j; return S;
  }
  /** And on over the far one. */
  function far(x0, z0, y, cx, cz, j, S, M) {
    const ac = Math.abs(cx), as = Math.abs(cz), n = OUT.n; for (; j < J; j++) {
      const d = D[j], x = x0 + X1 + cx * d, z = z0 + X1 + cz * d, u = x / 32 - 0.5, v = z / 32 - 0.5; if (S > most[M + j]) return; if (!(u >= 0 && v >= 0 && u < FAR_N - 1 && v < FAR_N - 1)) break;
      const hr = HALFWAY[j], ht = d * TURN, V = y + S * (S >= 0 ? d - hr : d + hr), ex = ac * hr + as * ht, ez = as * hr + ac * ht, i0 = Math.max(0, (x - ex) / 512 | 0), i1 = Math.min(n - 1, (x + ex) / 512 | 0), j0 = Math.max(0, (z - ez) / 512 | 0) * n, j1 = Math.min(n - 1, (z + ez) / 512 | 0) * n;
      if (V < out[j0 + i0]) out[j0 + i0] = V; if (V < out[j0 + i1]) out[j0 + i1] = V; if (V < out[j1 + i0]) out[j1 + i0] = V; if (V < out[j1 + i1]) out[j1 + i1] = V; steps++;
      const iu = u | 0, iv = v | 0, p = u - iu, q = v - iv, o = iv * FAR_N + iu, O = T.far[BAND[j]]; if (V < SEA && T.wetFar[o]) sees = true;
      const s = ((O[o] * (1 - p) + O[o + 1] * p) * (1 - q) + (O[o + FAR_N] * (1 - p) + O[o + FAR_N + 1] * p) * q - y) / d; if (s > S) S = s;
    }
    if (S < (SEA - y) / 90000) sees = true;                                                    // the sea goes on behind the end of the map
  }
  function sweep(L, x0, z0, y) {
    { const c = ((z0 + X0) / 4 | 0) * 1024 + ((x0 + X0) / 4 | 0); F[0][c] = -1e9; }
    for (let b = 0; b < RAYS; b += 2) {
      const t = (b + 1) * 2 * TURN, M = (RAYS + (b >> 1)) * (J + 1), S = (sees = false, near(L, x0, z0, y, Math.cos(t), Math.sin(t), 0, FORK, -1e9, M, 2 * TURN)), early = sees; if (end < 0 && !early) continue; const ended = end < 0;
      for (let a = b; a < b + 2; a++) { sees = early; if (ended) { if (sees) sea[Math.floor((Math.atan2(CX[a], -CZ[a]) / (2 * Math.PI) + 1) * SECTORS) % SECTORS] = 1; continue; } const cx = CX[a], cz = CZ[a], M = a * (J + 1), s = near(L, x0, z0, y, cx, cz, FORK, J, S, M, TURN); if (end >= 0) far(x0, z0, y, cx, cz, end, s, M); if (sees) sea[Math.floor((Math.atan2(cx, -cz) / (2 * Math.PI) + 1) * SECTORS) % SECTORS] = 1; }
    }
  }
  /** One bit for everything there is, see `places` in sight.ts. */
  function look(state) {
    for (const f of F) f.fill(1e9); out.fill(1e9); sea.fill(0); steps = 0; const eyes = lenses(track, state); let mx = 0, mz = 0, my = 1e9; for (const [x, z, y] of eyes) { mx += x / eyes.length; mz += z / eyes.length; my = Math.min(my, y); } limits(mx, mz, my); const L = T.near[Math.max(0, state.room)]; for (const e of eyes) sweep(L, e[0], e[1], e[2]);
    const at = places(G.n, pieces(track.data.count)), bits = new Uint8Array(at.end >> 3), set = i => { bits[i >> 3] |= 1 << (i & 7); };
    for (let i = 0; i < G.n; i++) { let see = false; for (let f = 0; f < F.length && !see; f++) { const A = F[f], C = G.cells[f], H = G.high[f]; for (let k = G.first[f][i], e = G.first[f][i + 1]; k < e; k++) if (H[k] > A[C[k]]) { see = true; break; } } if (see) set(i); }
    for (let f = 0; f < F.length; f++) { const A = F[f], H = T.tops[f], n = FIELDS[f].n, c = FIELDS[f].cell, w = Math.max(1, c / 32); for (let k = 0; k < A.length; k++) if (H[k] > A[k] && H[k] > -14) { const i = Math.floor((k % n) * c / 32), j = Math.floor(Math.floor(k / n) * c / 32); for (let b = 0; b < w; b++) for (let a = 0; a < w; a++) set(at.near + (j + b) * 128 + i + a); } }
    for (let k = 0; k < out.length; k++) if (T.outer[k] > out[k] && T.outer[k] > -14) set(at.far + k);
    for (let f = 0; f < 2; f++) { const A = F[f], n = FIELDS[f].n, c = FIELDS[f].cell; for (let k = 0; k < A.length; k++) { if (A[k] > 1e8) continue; const x = (k % n) * c, z = (k / n | 0) * c; if (Math.hypot(x - NEAR / 2 - mx, z - NEAR / 2 - mz) > MEADOW) continue; let h = T.blades[(z / 4) * 1024 + x / 4]; if (f) h = Math.max(h, T.blades[(z / 4) * 1024 + x / 4 + 1], T.blades[(z / 4 + 1) * 1024 + x / 4], T.blades[(z / 4 + 1) * 1024 + x / 4 + 1]); if (h > A[k]) set(at.grass + (z >> 4) * 256 + (x >> 4)); } }
    for (const [r, o] of [[G.road, at.road], [G.rides, at.rides]]) for (let p = 0; p + 1 < r.first.length; p++) for (let k = r.first[p], see = false; k < r.first[p + 1] && !see; k++) { const x = r.at[k * 3] + NEAR / 2, z = r.at[k * 3 + 1] + NEAR / 2, y = r.at[k * 3 + 2]; for (let f = 0; f < F.length; f++) if (y > F[f][(z / FIELDS[f].cell | 0) * FIELDS[f].n + (x / FIELDS[f].cell | 0)]) { see = true; set(o + p); break; } }
    for (let k = 0; k < SECTORS; k++) if (sea[k] || sea[(k + 1) % SECTORS] || sea[(k + SECTORS - 1) % SECTORS]) set(at.sea + k);
    return bits;
  }
  return { look, fields: F, get steps() { return steps; } };
}

/* ---------- all states ---------- */

/** Every room of every section of the road, and the places from which the title is filmed (world.json, `titleShots` in camera.ts). */
export function states(track, info) {
  const out = []; for (const [room, r] of ROOMS.entries()) for (let i = 0; i < pieces(track.data.count); i++) out.push({ room, i, ...r, s0: i * LONG - PAD, s1: (i + 1) * LONG + PAD });
  for (const p of info.shots ?? []) { const dx = p.tx - p.x, dz = p.tz - p.z, l = Math.hypot(dx, dz) || 1, r = Math.min(5, Math.max(0.6, l * 0.03)), wx = Math.abs(dz / l) * r + 0.4, wz = Math.abs(dx / l) * r + 0.4; out.push({ room: -1, name: p.name, box: [p.x - wx, p.z - wz, p.x + wx, p.z + wz, p.y + 0.15 * r + 0.6] }); }
  return out;
}

/** What is hidden for no more than so many pieces between two from which it is seen counts as seen: that is seldom, and makes the file a good deal smaller. */
const GAP = 1;
/** All states in the form that `readSight` in sight.ts reads. */
export function pack(w, all, load) {
  const road = pieces(w.track.data.count), n = w.lists.reduce((a, l) => a + l.count, 0), P = places(n, road), words = P.end >> 5, get = k => { const b = load(k); return new Uint32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)); }, out = [], put = v => { while (v > 127) { out.push(v & 127 | 128); v >>>= 7; } out.push(v); }; let under = null, note = '';
  for (let r = 0; r < ROOMS.length; r++) {
    const raw = Array.from({ length: road }, (_, i) => { const a = get(r * road + i); if (under) for (let k = 0; k < words; k++) a[k] |= under[i][k]; return a; }), rows = raw.map((a, i) => { const o = a.slice(); for (let b = 1; b <= GAP; b++) for (let c = 1; b + c <= GAP + 1; c++) if (raw[i - b] && raw[i + c]) for (let k = 0; k < words; k++) o[k] |= raw[i - b][k] & raw[i + c][k]; return o; });
    let was = new Uint32Array(words), turns = 0, seen = 0; const head = out.length; out.push(0, 0, 0, 0); for (let i = 0; i < road; i++) { const own = rows[i].slice(); if (under) for (let k = 0; k < words; k++) own[k] &= ~under[i][k]; const list = []; for (let k = 0; k < words; k++) for (let x = own[k] ^ was[k]; x; x &= x - 1) list.push(k * 32 + 31 - Math.clz32(x & -x)); put(list.length); let at = -1; for (const v of list) { put(v - at); at = v; } turns += list.length; was = own; for (let k = 0; k < P.near >> 5; k++) for (let x = rows[i][k]; x; x &= x - 1) seen++; }
    for (let k = 0; k < 4; k++) out[head + k] = turns >>> k * 8 & 255; note += `${note && ', '}room ${r}: ${(seen / road).toFixed(0)} things, ${(turns / road).toFixed(0)} turns a piece`; under = rows;
  }
  const boxes = all.map((s, k) => [s, k]).filter(([s]) => s.box), top = new DataView(new ArrayBuffer(22 + ROOMS.length * 6)), rest = []; top.setUint16(0, 1, true); for (let k = 0; k < 8; k++) top.setUint8(2 + k, parseInt(w.print.slice(k * 2, k * 2 + 2), 16)); top.setUint32(10, n, true); top.setUint16(14, road, true); top.setUint32(16, sumOf(w.lists), true); top.setUint8(20, ROOMS.length); top.setUint8(21, boxes.length); ROOMS.forEach((r, i) => [r.from, r.to, r.high].forEach((v, k) => top.setInt16(22 + i * 6 + k * 2, Math.round(v * 100), true)));
  for (const [s, k] of boxes) rest.push(new Uint8Array(new Float32Array(s.box).buffer), new Uint8Array(get(k).buffer)); return { bytes: Buffer.concat([new Uint8Array(top.buffer), Uint8Array.from(out), ...rest]), note };
}

if (!isMainThread) {
  const { data, info, T, G, next, only } = workerData, track = createTrack(data), S = searcher(track, T, G), all = states(track, info);
  for (;;) { const k = Atomics.add(next, 0, 1); if (k >= only.length || Atomics.load(next, 1)) break; const t = performance.now(), bits = S.look(all[only[k]]); parentPort.postMessage({ k: only[k], bits, ms: performance.now() - t, steps: S.steps }); }
} else if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const root = fileURLToPath(new URL('..', import.meta.url)), arg = (n, d) => { const i = process.argv.indexOf(`--${n}`); return i < 0 ? d : process.argv[i + 1]; }, file = join(root, 'public/assets/world/sight.png'), t0 = performance.now(), lap = s => console.log(`${((performance.now() - t0) / 1000).toFixed(0).padStart(4)} s  ${s}`);
  const w = await world(root); if (process.argv.includes('--check')) { const { readSight } = await import('../src/engine/sight.ts'), { decodePng } = await import('../src/engine/files.ts'); let is = 'there is none'; if (existsSync(file)) { const b = readFileSync(file); is = readSight(await decodePng(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)))?.print ?? 'it cannot be read'; } console.log(is === w.print ? 'sight.png fits the world' : `sight.png does not fit the world (${is}, wanted ${w.print}): node tools/bake-sight.mjs`); process.exit(is === w.print ? 0 : 1); }
  const store = join(root, '.cache/sight', w.print), info = { shots: w.land.info.shots }, all = states(w.track, w.land.info), name = k => join(store, `${k}.bits`), left = all.map((_, k) => k).filter(k => !existsSync(name(k))); mkdirSync(store, { recursive: true });
  if (left.length) {
    lap(`${left.length} of ${all.length} places are left`); const T = terrain(w); lap('the land as it is drawn'); const G = targets(w); lap(`${G.n} things`); const limit = +arg('for', 1e9) * 1000, next = new Int32Array(new SharedArrayBuffer(8)), many = Math.max(1, +(process.env.DK_THREADS ?? 2)); let done = 0, ms = 0;
    // spread over the road, so that both threads always have work of every kind
    await Promise.all(Array.from({ length: many }, () => new Promise((ok, no) => { const t = new Worker(new URL(import.meta.url), { execArgv: ['--disable-warning=ExperimentalWarning'], workerData: { data: w.track.data, info, T, G, next, only: left } }); t.on('message', m => { writeFileSync(`${name(m.k)}.new`, m.bits); renameSync(`${name(m.k)}.new`, name(m.k)); done++; ms += m.ms; if (performance.now() - t0 > limit) Atomics.store(next, 1, 1); }); t.on('error', no); t.on('exit', ok); })));
    lap(`${done} done, ${(ms / Math.max(1, done)).toFixed(0)} ms each`); if (done < left.length) { console.log(`${left.length - done} are left: call it again`); process.exit(2); }
  }
  const { bytes, note } = pack(w, all, k => new Uint8Array(readFileSync(name(k)))), W = 1024, H = Math.ceil(bytes.length / W), px = Buffer.alloc(W * H); px.set(bytes); const png = await sharp(px, { raw: { width: W, height: H, channels: 1 } }).toColourspace('b-w').png({ compressionLevel: 9, adaptiveFiltering: false, palette: false }).toBuffer(); writeFileSync(file, png); lap(`${note}; sight.png: ${(png.length / 1024).toFixed(0)} kB for ${(bytes.length / 1024).toFixed(0)} kB`);
  for (const old of readdirSync(join(root, '.cache/sight'))) if (old !== w.print) rmSync(join(root, '.cache/sight', old), { recursive: true, force: true });
}
