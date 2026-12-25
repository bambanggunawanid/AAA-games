/** Bakes what a car is to somebody who runs into it: for every car a grid of distances to its outside, negative within, read by src/game/shapes.ts.
 *    node tools/bake-cars.mjs [--look folder]          about 30 s, 0.6 GB; writes public/assets/world/cars.png, and with --look cuts through the result
 *  Solid is what a person sees as solid: cabin and glass are filled, gaps too narrow for a leg are closed, the bed of the pickup is full to just below
 *  its rim, and everything goes down to the road, so that nobody slips underneath. Run it again when a car in public/assets/models changes.
 *
 *  The picture is 8 bit grey, one number a cell, no picture of anything. Its first row is the head: sixteen-bit numbers, high byte first:
 *  version, number of cars, step in mm, nx, ny, nz, then x, y, z of the first point in mm (plus 32768). Then for each car nx * ny rows of nz points.
 *  A byte b stands for a distance: up to 32 cm in half centimetres, farther in steps of 1.5 cm, see `code`. */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';
import { openGlb } from './pack-models.mjs';

export const CARS = ['wagon', 'van', 'pickup'], STEP = 0.08, LO = [-1.68, -0.24, -3.36], N = [43, 35, 85];          // the same box for all of them, half a metre more than the longest
const FINE = 0.0125, STEER = 0.145;                            // cells of the first, exact pass; as far as the front wheels turn in the hairpins
const LOW = 0.8;                                               // what hangs lower than this reaches down to the road; mirrors do not
const LEG = 0.055, RIM = 0.04, THIN = 2;                       // half the width of a gap that counts as closed; how far below its rim the bed is full; half as thick as an aerial, in fine cells

/** Metres to a byte. */
export const code = d => { const a = Math.min(127, Math.round(Math.abs(d) <= 0.32 ? Math.abs(d) * 200 : 64 + (Math.abs(d) - 0.32) / 0.015)); return 128 + (d < 0 ? -a : a); };
export const decode = b => { const a = Math.abs(b - 128); return (b < 128 ? -1 : 1) * (a <= 64 ? a / 200 : 0.32 + (a - 64) * 0.015); };

/** Triangles of the finest car with its wheels at their hubs, nine numbers each. */
export function trianglesOf(file, kind) {
  const { j, bin } = openGlb(readFileSync(file)), out = [], at = new Map((j.nodes ?? []).map(n => [n.name, n]));
  const read = i => {
    const a = j.accessors[i], v = j.bufferViews[a.bufferView], o = bin.byteOffset + (v.byteOffset ?? 0) + (a.byteOffset ?? 0), size = { SCALAR: 1, VEC3: 3 }[a.type],
      A = { 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array }[a.componentType], w = size * A.BYTES_PER_ELEMENT, st = v.byteStride || w, d = new A(a.count * size), b = Buffer.from(d.buffer);
    for (let k = 0; k < a.count; k++) Buffer.from(bin.buffer, o + k * st, w).copy(b, k * w); return d;
  };
  const put = (node, turn = 0) => {
    const t = node.translation ?? [0, 0, 0], c = Math.cos(turn), s = Math.sin(turn);
    for (const p of j.meshes[node.mesh].primitives) {
      const P = read(p.attributes.POSITION), I = p.indices === undefined ? null : read(p.indices), n = I ? I.length : P.length / 3;
      for (let k = 0; k < n; k++) { const q = (I ? I[k] : k) * 3, x = P[q], z = P[q + 2]; out.push(x * c + z * s + t[0], P[q + 1] + t[1], z * c - x * s + t[2]); }
    }
  };
  put(at.get(`${kind}_LOD0`)); for (const w of ['fl', 'fr']) for (const a of [-STEER, 0, STEER]) put(at.get(`wheel_${w}`), a); for (const w of ['rl', 'rr']) put(at.get(`wheel_${w}`)); return Float32Array.from(out);
}

const M = N.map(n => Math.round((n - 1) * STEP / FINE)), [MX, MY, MZ] = M, cell = (x, y, z) => (x * MY + y) * MZ + z;

/** Squared distance, in fine cells, from every cell to the nearest one whose mark is `want` (parabolas, one axis after the other). */
function distances(mark, want) {
  const d = new Float32Array(mark.length), most = Math.max(...M), f = new Float64Array(most), v = new Int32Array(most), z = new Float64Array(most + 1); for (let i = 0; i < d.length; i++) d[i] = mark[i] === want ? 0 : 1e12;
  const line = (o, st, n) => {
    let any = false; for (let i = 0; i < n; i++) { f[i] = d[o + i * st]; if (f[i] < 1e12) any = true; } if (!any) return; let k = 0; v[0] = 0; z[0] = -1e20; z[1] = 1e20;
    for (let q = 1; q < n; q++) { let s; do { const r = v[k]; s = (f[q] + q * q - f[r] - r * r) / (2 * q - 2 * r); } while (s <= z[k] && --k >= 0); k++; v[k] = q; z[k] = s; z[k + 1] = 1e20; }
    k = 0; for (let q = 0; q < n; q++) { while (z[k + 1] < q) k++; const r = q - v[k]; d[o + q * st] = r * r + f[v[k]]; }
  };
  for (let x = 0; x < MX; x++) for (let y = 0; y < MY; y++) line(cell(x, y, 0), 1, MZ); for (let x = 0; x < MX; x++) for (let k = 0; k < MZ; k++) line(cell(x, 0, k), MZ, MY);
  for (let y = 0; y < MY; y++) for (let k = 0; k < MZ; k++) line(cell(0, y, k), MY * MZ, MX); return d;
}

/** 1 = solid, on the fine cells. */
function fill(T) {
  const S = new Uint8Array(MX * MY * MZ), put = (x, y, z) => {
    const i = Math.floor((x - LO[0]) / FINE), j = Math.floor((y - LO[1]) / FINE), k = Math.floor((z - LO[2]) / FINE); if (i >= 0 && j >= 0 && k >= 0 && i < MX && j < MY && k < MZ) S[cell(i, j, k)] = 1;
  };
  for (let t = 0; t < T.length; t += 9) {
    const u = [T[t + 3] - T[t], T[t + 4] - T[t + 1], T[t + 5] - T[t + 2]], v = [T[t + 6] - T[t], T[t + 7] - T[t + 1], T[t + 8] - T[t + 2]],
      n = Math.ceil(Math.max(Math.hypot(...u), Math.hypot(...v), Math.hypot(u[0] - v[0], u[1] - v[1], u[2] - v[2])) / (FINE * 0.6)) || 1;
    for (let a = 0; a <= n; a++) for (let b = 0; a + b <= n; b++) put(T[t] + (u[0] * a + v[0] * b) / n, T[t + 1] + (u[1] * a + v[1] * b) / n, T[t + 2] + (u[2] * a + v[2] * b) / n);
  }
  const low = Math.floor((LOW - LO[1]) / FINE), top = new Int32Array(MX * MZ).fill(-1);
  for (let x = 0; x < MX; x++) for (let z = 0; z < MZ; z++) {
    let y = 0; while (y < MY && !S[cell(x, y, z)]) y++; if (y < low) for (let k = 0; k < y; k++) S[cell(x, k, z)] = 1; for (y = MY - 1; y >= 0; y--) if (S[cell(x, y, z)]) { top[x * MZ + z] = y; break; }
  }
  // rain on it: where it would stand, the car is full, which fills the bed of the pickup up to the lowest place of its rim
  const level = new Int32Array(MX * MZ).fill(1e9), heap = Array.from({ length: MY + 1 }, () => []), seen = new Uint8Array(MX * MZ), visit = (x, z, y) => {
    const i = x * MZ + z; if (x < 0 || z < 0 || x >= MX || z >= MZ || seen[i]) return; seen[i] = 1; level[i] = Math.max(top[i], y); heap[level[i] + 1].push(i);
  };
  for (let x = 0; x < MX; x++) { visit(x, 0, -1); visit(x, MZ - 1, -1); } for (let z = 0; z < MZ; z++) { visit(0, z, -1); visit(MX - 1, z, -1); }
  for (let h = 0; h <= MY; h++) for (let k = 0; k < heap[h].length; k++) { const i = heap[h][k], x = i / MZ | 0, z = i % MZ; visit(x - 1, z, h - 1); visit(x + 1, z, h - 1); visit(x, z - 1, h - 1); visit(x, z + 1, h - 1); }
  const rim = Math.round(RIM / FINE); for (let i = 0; i < top.length; i++) for (let y = top[i] + 1; top[i] >= 0 && y <= level[i] - rim; y++) S[cell(i / MZ | 0, y, i % MZ)] = 1;
  // air is where something as thick as a leg can get to from far away: neither through the grille nor through the gap above a wheel
  const r2 = (LEG / FINE) ** 2, room = distances(S, 1), air = new Uint8Array(S.length), next = [cell(0, MY - 1, 0)]; air[next[0]] = 1; const go = (ok, i) => { if (ok && !air[i] && room[i] > r2) { air[i] = 1; next.push(i); } };
  while (next.length) { const i = next.pop(), z = i % MZ, y = (i / MZ | 0) % MY, x = i / (MY * MZ) | 0; go(z > 0, i - 1); go(z < MZ - 1, i + 1); go(y > 0, i - MZ); go(y < MY - 1, i + MZ); go(x > 0, i - MY * MZ); go(x < MX - 1, i + MY * MZ); }
  const d = distances(air, 1); for (let i = 0; i < d.length; i++) S[i] = d[i] <= r2 ? 0 : 1; whiskers(S); return S;
}

/** An aerial gives way: what is thinner than two fingers and stands up by itself is taken off again. */
function whiskers(S) {
  const deep = distances(S, 0), core = new Uint8Array(S.length); for (let i = 0; i < core.length; i++) core[i] = deep[i] > THIN * THIN ? 1 : 0; const near = distances(core, 1), thin = new Uint8Array(S.length);
  for (let i = 0; i < thin.length; i++) thin[i] = S[i] && near[i] > (THIN + 1) ** 2 ? 1 : 0;
  for (let s = 0; s < thin.length; s++) {
    if (thin[s] !== 1) continue; const all = [s], lo = [1e9, 1e9, 1e9], hi = [-1, -1, -1]; thin[s] = 2;
    for (let n = 0; n < all.length; n++) {
      const i = all[n], z = i % MZ, y = (i / MZ | 0) % MY, x = i / (MY * MZ) | 0; [x, y, z].forEach((c, a) => { lo[a] = Math.min(lo[a], c); hi[a] = Math.max(hi[a], c); });
      for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) for (let c = -1; c < 2; c++) { const k = i + cell(a, b, c); if (thin[k] === 1) { thin[k] = 2; all.push(k); } }
    }
    const size = lo.map((l, a) => (hi[a] - l + 1) * FINE);
    if (size[1] > 0.25 && size[0] < 0.12 && size[1] > size[2] * 1.2) { for (const i of all) S[i] = 0; console.log(`  an aerial of ${size[1].toFixed(2)} m at ${lo.map((l, a) => (LO[a] + (l + hi[a]) / 2 * FINE).toFixed(2)).join(' ')} left out`); }
  }
}

/** Metres to the outside at the points of the coarse grid, order x, y, z. */
export function bake(T) {
  const S = fill(T), G = new Float32Array(N[0] * N[1] * N[2]); let fine = distances(S, 1); for (let i = 0; i < fine.length; i++) fine[i] = S[i] ? 0 : Math.sqrt(fine[i]) - 0.5; const inner = distances(S, 0);
  for (let i = 0; i < fine.length; i++) if (S[i]) fine[i] = 0.5 - Math.sqrt(inner[i]);
  const at = (d, x, y, z) => {
    const p = [x, y, z].map((c, a) => Math.min(M[a] - 1.001, Math.max(0, (c - LO[a]) / FINE - 0.5))), i = p.map(Math.floor), f = p.map((c, a) => c - i[a]); let s = 0;
    for (let k = 0; k < 8; k++) s += d[cell(i[0] + (k & 1), i[1] + (k >> 1 & 1), i[2] + (k >> 2))] * (k & 1 ? f[0] : 1 - f[0]) * (k & 2 ? f[1] : 1 - f[1]) * (k & 4 ? f[2] : 1 - f[2]); return s;
  };
  for (let x = 0, i = 0; x < N[0]; x++) for (let y = 0; y < N[1]; y++) for (let z = 0; z < N[2]; z++, i++) G[i] = at(fine, LO[0] + x * STEP, LO[1] + y * STEP, LO[2] + z * STEP) * FINE;
  // coarse cells round off what is thin: mirrors, the edges of the bonnet. Wherever a place of the outside would stick out, the points around it give way
  const skin = [];
  for (let x = 1; x < MX - 1; x++) for (let y = 1; y < MY - 1; y++) for (let z = 1; z < MZ - 1; z++) { const i = cell(x, y, z); if (S[i] && !(S[i - 1] && S[i + 1] && S[i - MZ] && S[i + MZ] && S[i - MY * MZ] && S[i + MY * MZ])) skin.push(x, y, z); }
  for (let turn = 0; turn < 40; turn++) {
    let worst = 0; for (let s = 0; s < skin.length; s += 3) {
      const p = [0, 1, 2].map(a => (skin[s + a] + 0.5) * FINE / STEP), i = p.map(Math.floor), f = p.map((c, a) => c - i[a]), w = [], k8 = []; let v = 0, ww = 0;
      for (let k = 0; k < 8; k++) {
        const q = ((i[0] + (k & 1)) * N[1] + i[1] + (k >> 1 & 1)) * N[2] + i[2] + (k >> 2), c = (k & 1 ? f[0] : 1 - f[0]) * (k & 2 ? f[1] : 1 - f[1]) * (k & 4 ? f[2] : 1 - f[2]); k8.push(q); w.push(c); v += G[q] * c; ww += c * c;
      }
      const over = v - 0.004; if (over <= 0) continue; worst = Math.max(worst, over); for (let k = 0; k < 8; k++) G[k8[k]] -= over * w[k] / ww;
    }
    if (worst < 0.002) break;
  }
  return G;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const root = fileURLToPath(new URL('..', import.meta.url)), models = join(root, 'public/assets/models'), W = N[2], H = 1 + CARS.length * N[0] * N[1], out = Buffer.alloc(W * H),
    look = process.argv.includes('--look') ? process.argv[process.argv.indexOf('--look') + 1] : null;
  [1, CARS.length, Math.round(STEP * 1000), ...N, ...LO.map(x => Math.round(x * 1000) + 32768)].forEach((v, i) => out.writeUInt16BE(v, i * 2));
  for (const [c, kind] of CARS.entries()) {
    const t = Date.now(), G = bake(trianglesOf(join(models, `${kind}.glb`), kind)); let full = 0; G.forEach((d, i) => { out[W * (1 + c * N[0] * N[1]) + i] = code(d); if (d < 0) full++; });
    console.log(`${kind}: ${(full * STEP ** 3).toFixed(2)} m3 solid, ${((Date.now() - t) / 1000).toFixed(1)} s`);
    if (look) {
      mkdirSync(look, { recursive: true });
      const cut = async (name, w, h, f) => {
        const b = Buffer.alloc(w * h * 3);
        for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
          const d = f(x, h - 1 - y), o = (y * w + x) * 3, line = Math.abs(d) < 0.02 ? 0 : 1; b[o] = line * (d < 0 ? 200 + d * 150 : 120 - d * 100); b[o + 1] = line * 120; b[o + 2] = line * (d < 0 ? 60 : 200);
        }
        await sharp(b, { raw: { width: w, height: h, channels: 3 } }).resize(w * 6, h * 6, { kernel: 'cubic' }).png().toFile(join(look, `${kind}-${name}.png`));
      };
      const g = (x, y, z) => G[(x * N[1] + y) * N[2] + z]; await cut('side0', N[2], N[1], (x, y) => g(21, y, x)); await cut('side8', N[2], N[1], (x, y) => g(29, y, x)); await cut('top', N[2], N[0], (x, y) => g(y, 11, x));
      await cut('front', N[0], N[1], (x, y) => g(x, y, 60));
    }
  }
  const png = await sharp(out, { raw: { width: W, height: H, channels: 1 } }).toColourspace('b-w').png({ compressionLevel: 9, adaptiveFiltering: true, palette: false }).toBuffer();
  writeFileSync(join(root, 'public/assets/world/cars.png'), png); console.log(`cars.png: ${(png.length / 1024).toFixed(0)} kB for ${(out.length / 1024).toFixed(0)} kB of numbers`);
}
