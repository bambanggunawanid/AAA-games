/** Bakes the models as the light way of drawing takes them: levels that are better and lighter than those in the model files, and simple bodies that only throw shadows. src/engine/coarse.ts reads them.
 *    node tools/bake-coarse.mjs [--only name] [--file grass,props] [--part 1/12 --work dir] [--list 1]          writes public/assets/world/coarse.png, and with --list says what became of each model
 *  Every level is made from the finest one or the second one, of corners that are there already: so pictures, colours and bones stay right, and what is kept is only a list of triangles. With each level comes how
 *  far it lies from the finest one, seen from outside: of all places that can be seen, 49 of 50 are nearer than that, and 199 of 200 nearer than twice that. src/engine/levels.ts says from this which ones a thing
 *  needs that stands beside the road; the others are not even kept, and the light way never loads them. Colours count as well (`unlike`): a barn without its white frames lies close to one with them, but nobody takes it
 *  for the same. And where nothing better is found, the levels of the file stay, at the distances where the game has always drawn them.
 *  Whole, it takes twelve minutes. --file does only these model files again and leaves the others as they are; --part does one of several shares and leaves it in a folder of your own; the last one puts all of them together.
 *  Run it again when a file in public/assets/models changes; tests/engine/coarse.test.ts says when it was forgotten. Tools that sort the corners of the models call `follow`. */
import { createHash } from 'node:crypto';
import { existsSync, readFileSync, readdirSync, renameSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { deserialize, serialize } from 'node:v8';
import { MeshoptEncoder, MeshoptSimplifier } from 'meshoptimizer';
import sharp from 'sharp';
import { openGlb } from './pack-models.mjs';

const assets = fileURLToPath(new URL('../public/assets/', import.meta.url)), models = join(assets, 'models'), target = join(assets, 'world/coarse.png');
/** Files with nothing in them that could be lighter. */
const SKIP = /^(rider_anim|shrubs)$/;
const PEOPLE = /^(rider|alien)_/, TREE = /^(oak|cypress|pine|euca|palm)_/;
/** Tufts: from far away four upright cards, each cut in two across, only to bend in the wind. Uncut they have the same shape and half of the triangles. */
const TUFT = /^(grass|flower|thistle)_/;
/** Flat pictures, cloth in the wind, people who wave: only their own levels. */
const OWN = /^(gull|flag_|bunting|tent|fan_)/;
/** Distances from the finest level that are tried, in metres. No level may have more triangles than MOST. LOST: one that lacks a part of its model, a tenth of its size and more than a hand's width, is none.
 *  THIN: so much of the area that it covers a level may lose, and more of it the rougher it is: a lattice without its bars lies close to one with them, but one looks through it. */
const STEPS = [0.003, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03, 0.045, 0.07, 0.1, 0.15, 0.25, 0.4, 0.8], MOST = 7000, LOST = 0.1, THIN = [0.08, 0.4];
/** What moves can be anywhere, so it gets a level for each time that the distance doubles. The first one is what is seen close by; if none is as close to the finest one as it should be, the closest does: the finest itself has ten times as many. */
const MOVES = [0.004, 0.008, 0.016, 0.032, 0.064, 0.13, 0.26], CARS = [0.012, 0.018, 0.032, 0.064, 0.13, 0.26];
/** Two boards: their second level has trucks and wheels in one piece with the deck and is what one sees from farther away. Close by those are pieces of their own, and there the light way takes a lighter deck, `deck_near`
 *  and `jetboard_near`. How rough the second level is cannot be told from the first one; it is the measure for all after it. */
const BOARDS = ['deck', 'jetboard'];
/** How far the wood of a tree may lie beside that of the same level in its file, on its first three levels: its leaves are what one looks at, and they stay as they are. */
const TRUNK = [0.005, 0.02, 0.05];
/** What a shadow may miss, in metres: a texel of the near shadow box is 1.5 cm wide. And bodies whose shadow is thrown by one piece for all their parts. */
const CAST = [[/^(rider|alien)_/, 0.025], [/^(wagon|van|pickup)$/, 0.08], [/^(deck|jetboard)$/, 0.008], [/^(hover_|skate_|launcher)/, 0.015], [/^drone$/, 0.02]], WHEELS = ['wheel_fl', 'wheel_fr', 'wheel_rl', 'wheel_rr'], WITH = { wagon: WHEELS, van: WHEELS, pickup: WHEELS };

const COMP = { 5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array }, SIZE = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 };
function reader({ j, bin }) {
  return i => {
    const a = j.accessors[i], v = j.bufferViews[a.bufferView], A = COMP[a.componentType], k = SIZE[a.type], n = a.count * k, o = (v.byteOffset ?? 0) + (a.byteOffset ?? 0), w = A.BYTES_PER_ELEMENT, st = v.byteStride && v.byteStride !== k * w ? v.byteStride : 0, out = new A(n);
    if (!st) Buffer.from(out.buffer).set(bin.subarray(o, o + n * w)); else for (let e = 0; e < a.count; e++) Buffer.from(out.buffer, e * k * w, k * w).set(bin.subarray(o + e * st, o + e * st + k * w));
    return a.normalized ? Float32Array.from(out, x => Math.max(-1, x / { 5120: 127, 5121: 255, 5122: 32767, 5123: 65535 }[a.componentType])) : out;
  };
}
const glass = m => m?.extras?.dk_shader === 'glass', leafy = m => m?.alphaMode === 'MASK' || m?.extras?.dk_shader === 'foliage';

/** Several primitives as one mesh. `parts` says where the corners of each of them begin and whose they are; no triangle ever mixes two. `move` puts wheels at their hubs. */
export function meshOf(g, list, take = () => true) {
  const read = reader(g), P = [], N = [], T = [], C = [], I = [], parts = []; let n = 0;
  for (const { node, move } of list) for (const [prim, p] of g.j.meshes[node.mesh].primitives.entries()) {
    const m = g.j.materials?.[p.material]; if (!take(m)) continue; const A = p.attributes, pos = read(A.POSITION), count = pos.length / 3, of = (k, size, or) => { if (A[k] === undefined) return Array.from({ length: count }, () => or).flat(); return read(A[k]); };
    for (let i = 0; i < pos.length; i++) P.push(pos[i] + (move?.[i % 3] ?? 0)); for (const x of of('NORMAL', 3, [0, 1, 0])) N.push(x); for (const x of of('TEXCOORD_0', 2, [0, 0])) T.push(x); const c = A.COLOR_0 === undefined ? null : read(A.COLOR_0), k = c ? c.length / count : 0; for (let i = 0; i < count; i++) for (let a = 0; a < 3; a++) C.push(c ? c[i * k + a] : 1);
    for (const x of read(p.indices)) I.push(x + n); parts.push({ node: node.name, prim, move, first: n, end: n + count, mat: p.material }); n += count;
  }
  return { n, P: Float32Array.from(P), N: Float32Array.from(N), T: Float32Array.from(T), C: Float32Array.from(C), I: Uint32Array.from(I), parts, paint: g.paint };
}
/** A mesh as pieces of the file: for each primitive the triangles that are left of it, by its own corners. */
function piecesOf(m) {
  return m.parts.map(({ node, prim, move, first, end }) => { const list = []; for (let i = 0; i < m.I.length; i += 3) { const [a, b, c] = m.I.subarray(i, i + 3); if (a < first || a >= end) continue; if (b < first || b >= end || c < first || c >= end) throw new Error(`a triangle of ${node} mixes two primitives`); list.push(a - first, b - first, c - first); } return { node, prim, move, list }; }).filter(p => p.list.length);
}
/** Primitives as they are. */
const whole = (g, node, take = () => true) => g.j.meshes[node.mesh].primitives.map((p, prim) => ({ p, prim })).filter(({ p }) => take(g.j.materials?.[p.material])).map(({ prim }) => ({ node: node.name, prim, list: null }));

/** The pictures of a file, small: colour of the surface, metal and roughness, for each material. */
export async function paints(g) {
  const { j, bin } = g, S = 512, one = async t => { if (!t) return null; const x = j.textures[t.index], im = j.images[x.extensions?.EXT_texture_webp?.source ?? x.source], v = j.bufferViews[im.bufferView], { data, info } = await sharp(bin.subarray(v.byteOffset ?? 0, (v.byteOffset ?? 0) + v.byteLength)).removeAlpha().toColourspace('srgb').resize(S, S, { fit: 'inside', withoutEnlargement: true }).raw().toBuffer({ resolveWithObject: true }); return { data, w: info.width, h: info.height }; };
  g.paint = await Promise.all((j.materials ?? []).map(async m => { const p = m.pbrMetallicRoughness ?? {}; return { base: await one(p.baseColorTexture), orm: await one(p.metallicRoughnessTexture), factor: p.baseColorFactor ?? [1, 1, 1] }; })); return g;
}

/* ---------- how far two surfaces are apart, for somebody who looks from outside ---------- */
let seed = 1; const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647;
const M = 160;
/** Places on a mesh that can be seen from outside, and what it covers: it is drawn from 26 sides into small pictures of depth. `like`: another one that gives the frame of the pictures. */
export function visible(m, many, like) {
  const { P, I } = m;
  const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9], views = [], places = [], below = []; if (!like) for (const i of I) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], P[i * 3 + a]); hi[a] = Math.max(hi[a], P[i * 3 + a]); } const mid = like?.mid ?? lo.map((x, a) => (x + hi[a]) / 2), R = like?.R ?? (Math.hypot(...hi.map((x, a) => x - lo[a])) / 2 || 1), n = P.length / 3, X = new Float64Array(n), Y = new Float64Array(n), H = new Float64Array(n);
  for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) for (let z = -1; z <= 1; z++) {
    if (!x && !y && !z) continue; below.push(y < 0); const l = Math.hypot(x, y, z), f = [x / l, y / l, z / l], u0 = Math.abs(f[1]) > 0.9 ? [1, 0, 0] : [0, 1, 0], cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]], r = cross(u0, f), rl = Math.hypot(...r), right = r.map(v => v / rl), up = cross(f, right), Z = new Float32Array(M * M).fill(-1e9), tri = new Int32Array(M * M), pq = new Float32Array(M * M * 2);
    for (let i = 0; i < n; i++) { const a = P[i * 3] - mid[0], b = P[i * 3 + 1] - mid[1], c = P[i * 3 + 2] - mid[2]; X[i] = ((a * right[0] + b * right[1] + c * right[2]) / R + 1) * M / 2; Y[i] = ((a * up[0] + b * up[1] + c * up[2]) / R + 1) * M / 2; H[i] = a * f[0] + b * f[1] + c * f[2]; }
    for (let t = 0; t < I.length; t += 3) {
      const a = I[t], b = I[t + 1], c = I[t + 2], ax = X[a], ay = Y[a], bx = X[b] - ax, by = Y[b] - ay, cx = X[c] - ax, cy = Y[c] - ay, d = bx * cy - by * cx; if (Math.abs(d) < 1e-9) continue;
      const x0 = Math.max(0, Math.ceil(Math.min(ax, X[b], X[c]) - 0.5)), x1 = Math.min(M - 1, Math.floor(Math.max(ax, X[b], X[c]) - 0.5)), y0 = Math.max(0, Math.ceil(Math.min(ay, Y[b], Y[c]) - 0.5)), y1 = Math.min(M - 1, Math.floor(Math.max(ay, Y[b], Y[c]) - 0.5));
      for (let v = y0; v <= y1; v++) for (let u = x0; u <= x1; u++) { const px = u + 0.5 - ax, py = v + 0.5 - ay, p = (px * cy - py * cx) / d, q = (bx * py - by * px) / d; if (p < 0 || q < 0 || p + q > 1) continue; const h = H[a] + (H[b] - H[a]) * p + (H[c] - H[a]) * q; if (h > Z[v * M + u]) { const k = v * M + u; Z[k] = h; tri[k] = t; pq[k * 2] = p; pq[k * 2 + 1] = q; } }
    }
    views.push({ Z, right, up, f, look: m.paint && y >= 0 ? looks(m, Z, tri, pq) : null });
  }
  for (let i = 0; places.length < many && i < many * 100; i++) { const { Z, right, up, f } = views[Math.floor(rnd() * views.length)], k = Math.floor(rnd() * M * M); if (Z[k] < -1e8) continue; const u = ((k % M + 0.5) * 2 / M - 1) * R, v = ((Math.floor(k / M) + 0.5) * 2 / M - 1) * R; places.push([0, 1, 2].map(a => mid[a] + right[a] * u + up[a] * v + f[a] * Z[k])); }
  return { mid, R, masks: views.map(({ Z }) => Uint8Array.from(Z, h => (h > -1e8 ? 1 : 0))), looks: m.paint ? views.filter((_, i) => !below[i]).map(v => v.look) : null, places };
}
/** What one of these pictures shows, in eight numbers a pixel: colour, metal, roughness, and which way the surface looks, all of them as strong as one notices them. And the same in pictures half as large, and so on: sums, with the number of
 *  covered pixels behind them. */
const NUMBERS = 9, HALVES = 6;
function looks({ I, N, T, C, parts, paint }, Z, tri, pq) {
  const a = new Float32Array(M * M * NUMBERS); for (let k = 0; k < M * M; k++) {
    if (Z[k] < -1e8) continue; const t = tri[k], w = [1 - pq[k * 2] - pq[k * 2 + 1], pq[k * 2], pq[k * 2 + 1]], c = [I[t], I[t + 1], I[t + 2]], o = k * NUMBERS, { base, orm, factor } = paint[parts.find(p => c[0] < p.end).mat] ?? { factor: [1, 1, 1] }, mix = (d, n, i) => w[0] * d[c[0] * n + i] + w[1] * d[c[1] * n + i] + w[2] * d[c[2] * n + i], u = mix(T, 2, 0), v = mix(T, 2, 1);
    const texel = b => (Math.min(b.h - 1, Math.floor((v - Math.floor(v)) * b.h)) * b.w + Math.min(b.w - 1, Math.floor((u - Math.floor(u)) * b.w))) * 3, x = base && texel(base), y = orm && texel(orm);
    for (let i = 0; i < 3; i++) { a[o + i] = (base ? base.data[x + i] / 255 : 1) * factor[i] * mix(C, 3, i); a[o + 5 + i] = mix(N, 3, i) * 0.25; } if (orm) { a[o + 3] = orm.data[y + 2] / 255 * 0.3; a[o + 4] = orm.data[y + 1] / 255 * 0.15; } a[o + 8] = 1;
  }
  const all = [a]; for (let h = 1, n = M; h < HALVES; h++, n /= 2) { const from = all[h - 1], to = new Float32Array(n * n / 4 * NUMBERS); for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const o = ((y >> 1) * (n >> 1) + (x >> 1)) * NUMBERS, q = (y * n + x) * NUMBERS; for (let i = 0; i < NUMBERS; i++) to[o + i] += from[q + i]; } all.push(to); } return all;
}
/** How much two meshes look apart, for pixels of the size of these pictures, then of twice that size and so on: of each view the share of the covered pixels that anybody would notice, and of all views the worst. A white frame that has gone, a
 *  number plate, a picture that has slipped. Nobody sees things from below. ONE: a small part of a view,
 *  a tenth of its width, may change more than all of it, but not altogether: that would be a sign that nobody can read any more. */
const NOTICE = 0.1, ONE = 0.25, SOME = 0.15, MORE = 0.35;
export function unlike(a, b) {
  return Array.from({ length: HALVES }, (_, h) => {
    const full = 4 ** h, m = M >> h, side = Math.max(1, 16 >> h), row = Math.ceil(m / side); return Math.max(...a.looks.map((x, v) => {
      const p = x[h], q = b.looks[v][h], count = new Uint16Array(row * row), off = new Float32Array(row * row); let n = 0, sum = 0; for (let y = 0, k = 0; y < m; y++) for (let u = 0; u < m; u++, k += NUMBERS) { const s = p[k + 8], t = q[k + 8]; if (s < full / 4 || t < full / 4) continue; let d = 0; for (let i = 0; i < 8; i++) d += (p[k + i] / s - q[k + i] / t) ** 2; d = d * d / (d * d + NOTICE ** 4); n++; sum += d; const c = Math.floor(y / side) * row + Math.floor(u / side); count[c]++; off[c] += d; }
      let worst = 0; if (h < 4) for (let c = 0; c < count.length; c++) if (count[c] > side * side / 3) worst = Math.max(worst, off[c] / count[c]); return n < 12 ? 0 : Math.max(sum / n, worst * ONE);
    }));
  });
}
/** The same as a length, to be set beside the distance between two surfaces: whoever sees so many metres as FREE pixels, or looks from farther away, finds no more than SOME of it changed. Where the game has always drawn a level of the
 *  file (`today`: its look, and the length where it begins), it may be as much as there, up to MORE. `some`: another measure than SOME. */
export function lookMiss(look, R, today = [], some = SOME) {
  const px = 2 * R / M, at = (e, w) => { const h = Math.min(HALVES - 1, Math.max(0, Math.log2(w / px))), i = Math.floor(h); return e[i] + ((e[i + 1] ?? e[i]) - e[i]) * (h - i); }; let from = 0;
  for (let w = px / 8; w < px * 2 ** HALVES; w *= 1.1) { const was = today.findLast(t => w >= t.from); if (at(look, w) > Math.max(some, was ? Math.min(MORE, at(was.look, w)) : 0)) from = w * 1.1; } return from;
}
/** Share of the covered area that is lost or gained, looked at through squares of `wide` metres: a missing bar of a lattice counts, an edge that has moved a little inside of a square does not. */
export function thinner(a, b, wide) {
  const k = Math.max(1, Math.round(wide / (2 * a.R / M))); let all = 0, off = 0; for (let v = 0; v < a.masks.length; v++) for (let y = 0; y < M; y += k) for (let x = 0; x < M; x += k) { let p = 0, q = 0; for (let j = y; j < Math.min(M, y + k); j++) for (let i = x; i < Math.min(M, x + k); i++) { p += a.masks[v][j * M + i]; q += b.masks[v][j * M + i]; } all += p; off += Math.abs(p - q); } return off / Math.max(1, all);
}
/** A function that tells for a place how far the nearest triangle of a mesh is. Large meshes are sorted into cells first. */
function nearest({ P, I }) {
  const one = (p, i) => {
    const a = I[i] * 3, b = I[i + 1] * 3, c = I[i + 2] * 3, ux = P[b] - P[a], uy = P[b + 1] - P[a + 1], uz = P[b + 2] - P[a + 2], vx = P[c] - P[a], vy = P[c + 1] - P[a + 1], vz = P[c + 2] - P[a + 2], x = p[0] - P[a], y = p[1] - P[a + 1], z = p[2] - P[a + 2];
    const uu = ux * ux + uy * uy + uz * uz, uv = ux * vx + uy * vy + uz * vz, vv = vx * vx + vy * vy + vz * vz, pu = ux * x + uy * y + uz * z, pv = vx * x + vy * y + vz * z, d = uu * vv - uv * uv, f = d > 1e-18 ? (vv * pu - uv * pv) / d : -1, g = d > 1e-18 ? (uu * pv - uv * pu) / d : -1;
    if (f >= 0 && g >= 0 && f + g <= 1) return (x - f * ux - g * vx) ** 2 + (y - f * uy - g * vy) ** 2 + (z - f * uz - g * vz) ** 2;
    const s = uu ? Math.min(1, Math.max(0, pu / uu)) : 0, t = vv ? Math.min(1, Math.max(0, pv / vv)) : 0, ww = uu - 2 * uv + vv, w = ww ? Math.min(1, Math.max(0, (pv - pu + uu - uv) / ww)) : 0;
    return Math.min((x - s * ux) ** 2 + (y - s * uy) ** 2 + (z - s * uz) ** 2, (x - t * vx) ** 2 + (y - t * vy) ** 2 + (z - t * vz) ** 2, (x - ux - w * (vx - ux)) ** 2 + (y - uy - w * (vy - uy)) ** 2 + (z - uz - w * (vz - uz)) ** 2);
  };
  if (I.length < 1200) return p => { let best = 1e9; for (let i = 0; i < I.length; i += 3) best = Math.min(best, one(p, i)); return Math.sqrt(best); };
  const lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (const i of I) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], P[i * 3 + a]); hi[a] = Math.max(hi[a], P[i * 3 + a]); } const h = Math.max(...hi.map((x, a) => x - lo[a])) / 28 || 1, n = hi.map((x, a) => Math.floor((x - lo[a]) / h) + 1), cells = Array.from({ length: n[0] * n[1] * n[2] }, () => []), at = (x, a) => Math.min(n[a] - 1, Math.max(0, Math.floor((x - lo[a]) / h)));
  for (let i = 0; i < I.length; i += 3) { const r = [0, 1, 2].map(a => { const v = [0, 1, 2].map(k => P[I[i + k] * 3 + a]); return [at(Math.min(...v), a), at(Math.max(...v), a)]; }); for (let z = r[2][0]; z <= r[2][1]; z++) for (let y = r[1][0]; y <= r[1][1]; y++) for (let x = r[0][0]; x <= r[0][1]; x++) cells[(z * n[1] + y) * n[0] + x].push(i); }
  return p => { // shell after shell around the place, until nothing nearer can come
    const c = [0, 1, 2].map(a => at(p[a], a)), out = Math.hypot(...[0, 1, 2].map(a => Math.max(lo[a] - p[a], 0, p[a] - hi[a]))); let best = 1e9; for (let r = 0; r <= Math.max(...n); r++) {
      if (best < 1e8 && Math.sqrt(best) <= (r - 1) * h - out) break; for (let z = Math.max(0, c[2] - r); z <= Math.min(n[2] - 1, c[2] + r); z++) for (let y = Math.max(0, c[1] - r); y <= Math.min(n[1] - 1, c[1] + r); y++) for (let x = Math.max(0, c[0] - r); x <= Math.min(n[0] - 1, c[0] + r); x++) if (Math.max(Math.abs(x - c[0]), Math.abs(y - c[1]), Math.abs(z - c[2])) === r) for (const i of cells[(z * n[1] + y) * n[0] + x]) best = Math.min(best, one(p, i));
    } return Math.sqrt(best);
  };
}
const MANY = 500;
/** Something to compare others with: places on it that can be seen, and how far they are from it. */
export const measure = m => { seed = 1; return { seen: visible(m, MANY), near: nearest(m) }; };
/** 49 of 50 places that can be seen on either of them are nearer to the other one than this, and 199 of 200 nearer than twice this; and the share of the covered area that differs. */
export function compare(a, m) { seed = 1; const near = nearest(m), b = visible(m, MANY, a.seen), d = [...a.seen.places.map(near), ...b.places.map(a.near)].sort((x, y) => x - y), of = q => d[Math.min(d.length - 1, Math.floor(d.length * q))] ?? 0, far = Math.max(of(0.98), of(0.995) / 2); return { d: far, thin: thinner(a.seen, b, far * 3), look: a.seen.looks && b.looks ? unlike(a.seen, b) : null }; }
export const apart = (a, m) => compare(a, m).d;

/* ---------- fewer triangles ---------- */
/** Corners where two primitives meet: 2 keeps their border a border. `seams`: and those where the picture is cut, or a stone gets the wrong piece of it. */
function borders(m, seams = false) { const of = new Map(), out = new Uint8Array(m.n), key = i => `${m.P[i * 3]} ${m.P[i * 3 + 1]} ${m.P[i * 3 + 2]}`; if (seams) { const cut = new Map(); for (let i = 0; i < m.n; i++) { const k = key(i), uv = `${m.T[i * 2].toFixed(4)} ${m.T[i * 2 + 1].toFixed(4)} ${m.C[i * 3].toFixed(2)} ${m.C[i * 3 + 1].toFixed(2)} ${m.C[i * 3 + 2].toFixed(2)}`, was = cut.get(k); cut.set(k, was === undefined || was === uv ? uv : ''); } for (let i = 0; i < m.n; i++) if (cut.get(key(i)) === '') out[i] = 2; } if (m.parts.length < 2) return out; for (const [k, { first, end }] of m.parts.entries()) for (let i = first; i < end; i++) { const was = of.get(key(i)); of.set(key(i), was === undefined || was === k ? k : -1); } for (let i = 0; i < m.n; i++) if (of.get(key(i)) === -1) out[i] = 2; return out; }
/** The mesh with as few triangles as `miss` metres allow. `keen`: how much bent light and stretched pictures count against that. */
export function fewer(m, miss, keen, seams = false) {
  const A = new Float32Array(m.n * 8), k = MeshoptSimplifier.getScale(m.P, 3) || 1; for (let i = 0; i < m.n; i++) { A.set(m.N.subarray(i * 3, i * 3 + 3), i * 8); A.set(m.T.subarray(i * 2, i * 2 + 2), i * 8 + 3); A.set(m.C.subarray(i * 3, i * 3 + 3), i * 8 + 5); }
  const [I] = MeshoptSimplifier.simplifyWithAttributes(m.I, m.P, 3, A, 8, Array(8).fill(keen), seams ? m.sewn ??= borders(m, true) : m.lock ??= borders(m), 0, miss / k, ['Prune', 'Permissive']); return { ...m, I: Uint32Array.from(I) };
}

/** A tuft without its colours: they only say how far a corner bends in the wind. */
const plain = m => ({ ...m, C: new Float32Array(m.C.length) });

/** What stands beside the road, and the engine's own rules for it. Only baking asks for them: the builds call `follow` with an older Node, which cannot read TypeScript. */
let stands = new Set(), RANGES, levelsOf; const rules = async () => {
  ({ RANGES, levelsOf } = await import('../src/engine/scene.ts')); stands = new Set(['instances', 'dress', 'crowd'].flatMap(f => { const p = join(assets, 'world', `${f}.json`); return existsSync(p) ? JSON.parse(readFileSync(p, 'utf8')).types : []; }));
};

/** Where the game has always gone over to a level of the file, as the length that is FREE pixels there. Riders, cars: metres from riders.ts and stage.ts, for the lens of a phone; Infinity where nobody has ever drawn that level. */
const begins = (key, l, wide) => { const free = d => 1.3 * d / 1484; if (WITH[key]) return free([0, 26, 90][l] / 0.94); if (PEOPLE.test(key)) return free([0, 2.5, 13][l] / 0.61); if (BOARDS.includes(key)) return Infinity; if (!stands.has(key)) return Infinity; const r = RANGES.find(([re]) => re.test(key))[1]; return free(Math.max(2, r[Math.min(l - 1, r.length - 2)] - wide * 2.12)); };

/** Everything that is made of one file: for each model its levels and its body for shadows, in pieces, and how rough they are. */
export function coarsen(name, g, only = /./) {
  const by = new Map(), out = {}; for (const node of g.j.nodes) { if (node.mesh === undefined) continue; const m = /^(.+?)_LOD(\d)$/.exec(node.name), key = m ? m[1] : `${name}/${node.name}`; if (!by.has(key)) by.set(key, []); by.get(key)[m ? +m[2] : 0] = node; }
  const at = n => { const node = g.j.nodes.find(x => x.name === n); return { node, move: node.translation }; }, tris = m => m.I.length / 3; for (const b of BOARDS) if (by.has(b)) by.set(`${b}_near`, [by.get(b)[0]]);
  for (const [key, nodes] of by) {
    if (!only.test(key)) continue; const last = nodes.length - 1; if (TUFT.test(key)) { out[key] = { levels: [...nodes.map(n => whole(g, n)), piecesOf(fewer(plain(meshOf(g, [{ node: nodes[last] }])), 0.002, 0.05))] }; continue; }
    const solid = nodes.map(node => meshOf(g, [{ node }], m => !leafy(m))); if (!tris(solid[0])) continue;
    if (TREE.test(key)) {
      out[key] = { levels: solid.map((m, l) => { const own = tris(m) ? measure(m) : null; let best = m; if (own && TRUNK[l]) for (const step of STEPS) { const x = fewer(m, step, 0.05, !l); if (tris(x) >= tris(best)) continue; if (apart(own, x) > TRUNK[l]) break; best = x; } return best === m ? whole(g, nodes[l]) : [...piecesOf(best), ...whole(g, nodes[l], leafy)]; }) }; continue;
    }
    if (solid.some(m => !tris(m))) continue; const mixed = nodes.some(n => whole(g, n, leafy).length); if (mixed && !PEOPLE.test(key)) continue;
    const board = BOARDS.includes(key), from = board ? 1 : 0, finest = measure(solid[from]), size = MeshoptSimplifier.getScale(solid[0].P, 3), first = { m: solid[0], own: 0, tris: tris(solid[0]), miss: 0 }; let levels = [first];
    // whatever there could be: the file's own levels, and what the simplifier makes of the first two. Of those only the best: none of the others has fewer triangles and is as close
    const all = solid.slice(1).map((m, i) => ({ m, own: i + 1 })), made = (l, keen, seams, steps) => { for (const step of steps) all.push({ of: `${l} ${keen}`, m: fewer(solid[l], step, keen, seams) }); }; if (!OWN.test(key)) { made(from, 1, true, STEPS); made(from, 0.3, true, STEPS.filter(x => x > 0.006)); made(from, 0.1, false, STEPS.filter(x => x > 0.02)); if (last && !from) made(1, 0.3, true, STEPS); }
    const end = (f, or) => [0, 1, 2].map(k => { const a = solid[0].P; let v = or; for (let i = k; i < a.length; i += 3) v = f(v, a[i]); return v; }), min = end(Math.min, Infinity), max = end(Math.max, -Infinity), wide = Math.max(max[0] - min[0], max[2] - min[2]) / 2, some = !stands.has(key) && finest.seen.R < 0.6 ? SOME * 2 : SOME, today = solid.map((_, l) => ({ from: l ? begins(key, l, wide) : 0, own: l })); // where the game has always drawn which level of the file. Boards, wheels and gear are small, round and quick
    for (const [i, x] of all.entries()) { x.tris = tris(x.m); if (!x.own && (x.tris < 8 || x.tris > MOST || x.tris > first.tris * 0.7 || all.slice(0, i).some(y => y.of === x.of && Math.abs(y.tris - x.tris) < x.tris * 0.03))) { x.miss = Infinity; continue; } Object.assign(x, compare(finest, x.m)); if (x.own) { today[x.own].look = x.look; x.miss = board ? 0.002 : Math.min(today[x.own].from, Math.max(x.d, lookMiss(x.look, finest.seen.R, [], some))); } else x.miss = Math.max(x.d, lookMiss(x.look, finest.seen.R, today.filter(t => t.look && t.from < Infinity), some)); }
    if (OWN.test(key)) { for (let l = 1; l < all.length; l++) all[l].miss = Math.max(all[l].miss, all[l - 1].miss * 1.2); levels.push(...all); } else {
      const least = Math.min(...all.filter(x => x.own).map(x => x.thin)), good = all.filter(x => x.own || (x.d <= Math.max(size * LOST, 0.15) && x.thin <= Math.max(THIN[0] + THIN[1] * x.miss, least + 0.03))), best = good.filter(x => !good.some(y => y !== x && y.tris <= x.tris && y.miss <= x.miss && (y.tris < x.tris || y.miss < x.miss))).sort((x, y) => x.miss - y.miss);
      if (stands.has(key) && !WITH[key]) {
        const few = [first, ...best].slice(0, 16); levels = levelsOf(key, { miss: few.map(x => x.miss), lods: few, min, max }, RANGES.find(([re]) => re.test(key))[1]).take.map(l => few[l]);
      } else {
        if (board) levels = [all[0]]; for (const [i, far] of (WITH[key] ? CARS : MOVES).entries()) { const was = levels.at(-1), next = best.filter(x => x.miss <= far && x.miss > was.miss).sort((x, y) => x.tris - y.tris)[0] ?? (i || board ? undefined : best.find(x => x !== first && x.miss <= far * 2)); if (!next) continue; if (i === 0 && !board) levels = [next]; else if (next.tris < was.tris * 0.8) levels.push(next); }
      }
    }
    const hair = PEOPLE.test(key) ? l => whole(g, nodes[Math.min(l + 1, last)], leafy) : () => [], cast = CAST.find(([re]) => re.test(key)); out[key] = { miss: levels.map(x => +x.miss.toFixed(4)), levels: levels.map((x, l) => (x.own !== undefined ? whole(g, nodes[x.own], m => !leafy(m) || !PEOPLE.test(key)) : piecesOf(x.m)).concat(hair(l))) };
    if (cast) out[key].cast = piecesOf(fewer(meshOf(g, [{ node: nodes[Math.min(1, last)] }, ...(WITH[key] ?? []).map(at)], m => !glass(m) && !leafy(m)), cast[1], 0));
    if (!cast && levels.length === nodes.length && levels.every((x, l) => x.own === l) && !OWN.test(key)) delete out[key];
  }
  return out;
}

/* ---------- the file ---------- */
/** `all`: for each model file its sum, its primitives and its models, with their levels in pieces. */
export async function encode(all) {
  const files = {}, bytes = []; for (const [file, { sum, prims, models }] of Object.entries(all)) {
    const used = {}, light = {}; for (const [name, m] of Object.entries(models)) {
      const put = pieces => pieces.map(({ node, prim, move, list }) => {
        used[node] = prims[node]; const at = bytes.length; let v = 0; for (const x of list ?? []) { let d = x - v; v = x; d = d < 0 ? -d * 2 - 1 : d * 2; while (d > 127) { bytes.push(d & 127 | 128); d >>= 7; } bytes.push(d); } return [node, prim, list ? list.length / 3 : 0, list ? at : 0, ...(move ? [move] : [])];
      }); light[name] = { ...(m.miss ? { miss: m.miss } : {}), levels: m.levels.map(put), ...(m.cast ? { cast: put(m.cast) } : {}) };
    } files[file] = { sum, prims: used, models: light };
  }
  const head = Buffer.from(JSON.stringify({ v: 1, files })), W = 1024, H = Math.ceil((4 + head.length + bytes.length) / W), px = Buffer.alloc(W * H); px.writeUInt32LE(head.length, 0); px.set(head, 4); for (let i = 0; i < bytes.length; i++) px[4 + head.length + i] = bytes[i];
  return sharp(px, { raw: { width: W, height: H, channels: 1 } }).toColourspace('b-w').png({ compressionLevel: 9 }).toBuffer();
}
export async function decode(png) {
  const { data } = await sharp(png).extractChannel(0).raw().toBuffer({ resolveWithObject: true }), n = data.readUInt32LE(0), head = JSON.parse(data.subarray(4, 4 + n).toString('utf8')), steps = data.subarray(4 + n);
  const walk = (at, triangles) => { const list = new Uint32Array(triangles * 3); let v = 0; for (let i = 0; i < list.length; i++) { let x = 0, s = 0, c; do { c = steps[at++]; x |= (c & 127) << s; s += 7; } while (c & 128); v += x & 1 ? -(x + 1 >> 1) : x >> 1; list[i] = v; } return list; }, get = pieces => pieces.map(([node, prim, triangles, at, move]) => ({ node, prim, move, list: triangles ? walk(at, triangles) : null }));
  return Object.fromEntries(Object.entries(head.files).map(([file, { sum, prims, models }]) => [file, { sum, prims, models: Object.fromEntries(Object.entries(models).map(([name, m]) => [name, { miss: m.miss, levels: m.levels.map(get), cast: m.cast && get(m.cast) }])) }]));
}
/** Corners and triangles of all primitives of a file, by node. */
export const primsOf = ({ j }) => Object.fromEntries(j.nodes.filter(n => n.mesh !== undefined).map(n => [n.name, j.meshes[n.mesh].primitives.map(p => [j.accessors[p.attributes.POSITION].count, j.accessors[p.indices].count / 3])]));
/** The same file for models whose corners tools/pack-models.mjs has sorted. `open`: a model file as it was before. */
export async function follow(png, open) {
  await MeshoptEncoder.ready; const all = await decode(png); for (const [file, share] of Object.entries(all)) {
    const g = open(file); if (g.j.asset?.extras?.dk_packed) continue; const read = reader(g), known = new Map(), of = (node, prim) => { const k = `${node} ${prim}`; let m = known.get(k); if (!m) known.set(k, m = MeshoptEncoder.reorderMesh(Uint32Array.from(read(g.j.meshes[g.j.nodes.find(n => n.name === node).mesh].primitives[prim].indices)), true, true)); return m; };
    for (const m of Object.values(share.models)) for (const pieces of [...m.levels, m.cast ?? []]) for (const p of pieces) if (p.list) { const [to] = of(p.node, p.prim); p.list = p.list.map(v => to[v]); }
    for (const [node, list] of Object.entries(share.prims)) share.prims[node] = list.map(([, triangles], prim) => [of(node, prim)[1], triangles]);
  } return encode(all);
}
/** Of a file only its triangles count, so other pictures are no reason to bake again. */
export function sumOf({ j, bin }) { const h = createHash('sha256'); for (const m of j.meshes ?? []) for (const p of m.primitives) for (const i of [p.attributes.POSITION, p.indices]) { const a = j.accessors[i], v = j.bufferViews[a.bufferView], o = (v.byteOffset ?? 0) + (a.byteOffset ?? 0); h.update(bin.subarray(o, o + a.count * SIZE[a.type] * COMP[a.componentType].BYTES_PER_ELEMENT)); } return h.digest('base64url').slice(0, 12); }
export const files = () => readdirSync(models).filter(f => f.endsWith('.glb') && !SKIP.test(f)).map(f => f.slice(0, -4)).sort();

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2), opt = n => { const i = args.indexOf(`--${n}`); return i < 0 ? '' : args[i + 1]; }, only = new RegExp(opt('only') || '.'), t0 = Date.now(), [nth, of] = (opt('part') || '1/1').split('/').map(Number), at = i => join(opt('work') || '.', `coarse-${i}-of-${of}`), some = opt('file').split(',').filter(Boolean); await MeshoptSimplifier.ready; await rules(); let all = some.length ? await decode(readFileSync(target)) : {};
  for (const [i, f] of files().entries()) { if (i % of !== nth - 1 || (some.length && !some.includes(f))) continue; const g = await paints(openGlb(readFileSync(join(models, `${f}.glb`)))), m = coarsen(f, g, only); if (!Object.keys(m).length) delete all[f]; else all[f] = { sum: sumOf(g), prims: primsOf(g), models: m }; }
  const count = (prims, pieces) => pieces.reduce((n, p) => n + (p.list ? p.list.length / 3 : prims[p.node][p.prim][1]), 0); if (opt('list')) for (const { prims, models } of Object.values(all)) for (const [k, m] of Object.entries(models)) console.log(`${k.padEnd(18)} ${m.levels.map((l, i) => `${m.miss ? `${(m.miss[i] * 100).toFixed(1)} cm ` : ''}${count(prims, l)}${l.some(p => p.list) ? '' : '*'}`).join(', ')}${m.cast ? `; shadow ${count(prims, m.cast)}` : ''}`);
  if (of > 1) { writeFileSync(`${at(nth)}.new`, serialize(all)); renameSync(`${at(nth)}.new`, at(nth)); } const shares = Array.from({ length: of }, (_, i) => at(i + 1)), took = ((Date.now() - t0) / 1000).toFixed(0);
  if (of > 1 && !shares.every(existsSync)) console.log(`share ${nth} of ${of} done, ${took} s`); else {
    if (of > 1) { all = Object.assign({}, ...shares.map(p => deserialize(readFileSync(p)))); for (const p of shares) rmSync(p, { force: true }); }
    all = Object.fromEntries(Object.entries(all).sort(([a], [b]) => (a < b ? -1 : 1))); const out = await encode(all); if (!opt('only')) writeFileSync(target, out); let levels = 0, tris = 0, loaded = 0; for (const { prims, models } of Object.values(all)) for (const m of Object.values(models)) for (const l of [...m.levels, ...(m.cast ? [m.cast] : [])]) { loaded += count(prims, l); if (l.some(p => p.list)) { levels++; tris += count(prims, l); } }
    console.log(`${levels} levels and shadows of ${tris} triangles, ${(out.length / 1024).toFixed(0)} KB; all levels of these models together ${loaded} triangles; ${took} s`);
  }
}
