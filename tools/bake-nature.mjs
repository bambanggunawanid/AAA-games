/** Bakes what rocks and trees are to somebody who falls against them: for each a grid of distances to its outside, negative within, read by src/game/shapes.ts.
 *    node tools/bake-nature.mjs [--look folder]        about 10 s; writes public/assets/world/nature.png, and with --look cuts through the result
 *  Riders keep out of plain cylinders, because the game has to be fair to them. Bodies lie down on what is drawn: roots that spread, trunks that lean, the uneven back of an outcrop.
 *  Leaves are not solid, nor is anything higher than HIGH. Run it again when one of these models in public/assets/models changes.
 *
 *  The picture is 8 bit grey, no picture of anything. Its first rows are the head: sixteen-bit numbers, high byte first: version, number of models, then for each of them its step in mm, nx, ny, nz
 *  and x, y, z of its first point in mm (plus 32768). Then for each nx * ny rows of nz points, filled up with zeros. The names are in NATURE in src/game/shapes.ts, a byte means the same as in cars.png. */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import sharp from 'sharp';
import { code } from './bake-cars.mjs';
import { openGlb } from './pack-models.mjs';

/** File, model, size of a cell. */
const rocks = n => ['rocks.glb', n, 0.08], tree = (file, n) => [file, n, 0.12];
export const LIST = [...['a', 'b', 'c', 'd', 'e', 'f'].map(k => rocks(`rock_${k}`)), ['nature.glb', 'rock_mossy', 0.08], ['rocks.glb', 'outcrop_a', 0.13], ['rocks.glb', 'outcrop_b', 0.13], tree('oak_a.glb', 'oak_a'), tree('oak_b.glb', 'oak_b'), tree('oak_c.glb', 'oak_c'),
  tree('cypress_a.glb', 'cypress_a'), tree('cypress_b.glb', 'cypress_b'), tree('trees2.glb', 'pine_a'), tree('trees2.glb', 'pine_b'), tree('trees2.glb', 'euca_a'), tree('trees2.glb', 'euca_b')];
const HIGH = 3.4, WIDE = 1.9, DEEP = -0.3, MARGIN = 0.3;                    // of a tree only what a body can reach: so high, and so far around its foot; how far below the ground it goes on

/** Triangles of the finest level without leaves, nine numbers each. */
export function trianglesOf(file, name) {
  const { j, bin } = openGlb(readFileSync(file)), node = j.nodes.find(n => n.name === `${name}_LOD0`), out = [];
  const read = i => { const a = j.accessors[i], v = j.bufferViews[a.bufferView], o = bin.byteOffset + (v.byteOffset ?? 0) + (a.byteOffset ?? 0), size = { SCALAR: 1, VEC3: 3 }[a.type], A = { 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array }[a.componentType], w = size * A.BYTES_PER_ELEMENT, st = v.byteStride || w, d = new A(a.count * size), b = Buffer.from(d.buffer); for (let k = 0; k < a.count; k++) Buffer.from(bin.buffer, o + k * st, w).copy(b, k * w); return d; };
  for (const p of j.meshes[node.mesh].primitives) { if (/leaves/.test(j.materials[p.material]?.name ?? '')) continue; const P = read(p.attributes.POSITION), I = read(p.indices); for (const i of I) out.push(P[i * 3], P[i * 3 + 1], P[i * 3 + 2]); } return Float32Array.from(out);
}

/** Squared distance, in cells, from every cell to the nearest one whose mark is `want` (parabolas, one axis after the other). */
function distances(mark, want, [MX, MY, MZ]) {
  const d = new Float32Array(mark.length), most = Math.max(MX, MY, MZ), f = new Float64Array(most), v = new Int32Array(most), z = new Float64Array(most + 1); for (let i = 0; i < d.length; i++) d[i] = mark[i] === want ? 0 : 1e12;
  const line = (o, st, n) => {
    let any = false; for (let i = 0; i < n; i++) { f[i] = d[o + i * st]; if (f[i] < 1e12) any = true; } if (!any) return; let k = 0; v[0] = 0; z[0] = -1e20; z[1] = 1e20;
    for (let q = 1; q < n; q++) { let s; do { const r = v[k]; s = (f[q] + q * q - f[r] - r * r) / (2 * q - 2 * r); } while (s <= z[k] && --k >= 0); k++; v[k] = q; z[k] = s; z[k + 1] = 1e20; }
    k = 0; for (let q = 0; q < n; q++) { while (z[k + 1] < q) k++; const r = q - v[k]; d[o + q * st] = r * r + f[v[k]]; }
  };
  for (let x = 0; x < MX; x++) for (let y = 0; y < MY; y++) line((x * MY + y) * MZ, 1, MZ); for (let x = 0; x < MX; x++) for (let k = 0; k < MZ; k++) line(x * MY * MZ + k, MZ, MY);
  for (let y = 0; y < MY; y++) for (let k = 0; k < MZ; k++) line(y * MZ + k, MY * MZ, MX); return d;
}

/** The grid of one model: { step, n, lo, d } with distances in metres, order x, y, z. `lies`: it lies on the ground, so all below its skin is solid. */
export function bake(T, step, lies) {
  const lo = [9, 9, 9], hi = [-9, -9, -9]; for (let i = 0; i < T.length; i++) { lo[i % 3] = Math.min(lo[i % 3], T[i]); hi[i % 3] = Math.max(hi[i % 3], T[i]); }
  const a0 = lo.map((v, a) => (a === 1 ? DEEP : Math.max(v, -WIDE * 1.6) - MARGIN)), a1 = hi.map((v, a) => (a === 1 ? Math.min(v, HIGH) : Math.min(v, WIDE * 1.6)) + MARGIN), n = a0.map((v, a) => Math.ceil((a1[a] - v) / step) + 1), fine = step / 4;
  const M = n.map(k => (k - 1) * 4), [MX, MY, MZ] = M, cell = (x, y, z) => (x * MY + y) * MZ + z, inside = new Uint8Array(MX * MY * MZ);
  // Within is where a ray has gone in more often than out. The models are open below, and branches at their ends, so rays from three sides are asked: the one from above is enough for what lies on the ground,
  // two of three for a trunk
  const deep = [0, 1, 2].map(axis => {
    const D = new Int16Array(MX * MY * MZ), [u, v] = [0, 1, 2].filter(a => a !== axis), at = [0, 0, 0];
    for (let t = 0; t < T.length; t += 9) {
      const P = [0, 3, 6].map(k => [(T[t + k + u] - a0[u]) / fine, (T[t + k + v] - a0[v]) / fine, (T[t + k + axis] - a0[axis]) / fine]), area = (P[1][0] - P[0][0]) * (P[2][1] - P[0][1]) - (P[2][0] - P[0][0]) * (P[1][1] - P[0][1]); if (Math.abs(area) < 1e-9) continue;
      // which way it faces along the axis; x, z and y do not form a right-handed system in every order
      const way = Math.sign(area) * (axis === 1 ? -1 : 1), lo = [0, 1].map(k => Math.max(0, Math.floor(Math.min(P[0][k], P[1][k], P[2][k]) - 0.5))), hi = [0, 1].map(k => Math.min(M[k ? v : u] - 1, Math.ceil(Math.max(P[0][k], P[1][k], P[2][k]))));
      for (let i = lo[0]; i <= hi[0]; i++) for (let j = lo[1]; j <= hi[1]; j++) {
        const x = i + 0.50013, y = j + 0.49971, e = (a, b) => (P[b][0] - P[a][0]) * (y - P[a][1]) - (P[b][1] - P[a][1]) * (x - P[a][0]), w0 = e(1, 2) / area, w1 = e(2, 0) / area, w2 = e(0, 1) / area; if (w0 < 0 || w1 < 0 || w2 < 0) continue;
        const c = Math.min(M[axis] - 1, Math.floor(w0 * P[0][2] + w1 * P[1][2] + w2 * P[2][2] - 0.5)); if (c < 0) continue; at[u] = i; at[v] = j; at[axis] = c; D[cell(...at)] += way;
      }
    }
    const st = [MY * MZ, MZ, 1][axis], len = M[axis]; for (let i = 0; i < M[u]; i++) for (let j = 0; j < M[v]; j++) { at[u] = i; at[v] = j; at[axis] = 0; const o = cell(...at); let sum = 0; for (let k = len - 1; k >= 0; k--) { sum += D[o + k * st]; D[o + k * st] = sum; } } return D;
  });
  for (let i = 0; i < inside.length; i++) { const x = deep[0][i] > 0, y = deep[1][i] > 0, z = deep[2][i] > 0; inside[i] = (lies ? y || (x && z) : x + y + z > 1) ? 1 : 0; }
  // nothing slips under a stone
  if (lies) for (let x = 0; x < MX; x++) for (let z = 0; z < MZ; z++) { let y = 0; while (y < MY && !inside[cell(x, y, z)]) y++; if (y < MY && a0[1] + y * fine < 0.4) for (let k = 0; k < y; k++) inside[cell(x, k, z)] = 1; }
  const air = inside.map(v => 1 - v);
  const out = distances(air, 0, M), within = distances(air, 1, M), signed = i => (air[i] ? Math.sqrt(out[i]) - 0.5 : 0.5 - Math.sqrt(within[i])) * fine, d = new Float32Array(n[0] * n[1] * n[2]);
  for (let x = 0, i = 0; x < n[0]; x++) for (let y = 0; y < n[1]; y++) for (let z = 0; z < n[2]; z++, i++) {
    const p = [x, y, z].map((c, a) => Math.min(M[a] - 1.001, Math.max(0, c * 4 - 0.5))), q = p.map(Math.floor), f = p.map((c, a) => c - q[a]); let s = 0;
    for (let k = 0; k < 8; k++) s += signed(cell(q[0] + (k & 1), q[1] + (k >> 1 & 1), q[2] + (k >> 2))) * (k & 1 ? f[0] : 1 - f[0]) * (k & 2 ? f[1] : 1 - f[1]) * (k & 4 ? f[2] : 1 - f[2]); d[i] = s;
  }
  return { step, n, lo: a0, d };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const root = fileURLToPath(new URL('..', import.meta.url)), look = process.argv.includes('--look') ? process.argv[process.argv.indexOf('--look') + 1] : null, all = [];
  for (const [file, name, step] of LIST) {
    const t = Date.now(), g = bake(trianglesOf(join(root, 'public/assets/models', file), name), step, /^(rock|outcrop)/.test(name)); all.push(g); console.log(`${name}: ${g.n.join(' x ')} cells of ${step * 100} cm, ${(g.d.filter(v => v < 0).length * step ** 3).toFixed(2)} m3 solid, ${((Date.now() - t) / 1000).toFixed(1)} s`);
    if (look) {
      mkdirSync(look, { recursive: true }); const [nx, ny, nz] = g.n, k = Math.round(-g.lo[0] / step), at = Math.round((0.15 - g.lo[1]) / step), draw = async (what, w, h, f) => { const b = Buffer.alloc(w * h * 3); for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) { const d = f(x, h - 1 - y), o = (y * w + x) * 3, line = Math.abs(d) < step * 0.3 ? 0 : 1; b[o] = line * (d < 0 ? 200 + d * 150 : 120 - d * 60); b[o + 1] = line * 120; b[o + 2] = line * (d < 0 ? 60 : 200); } await sharp(b, { raw: { width: w, height: h, channels: 3 } }).resize(w * 8, h * 8, { kernel: 'cubic' }).png().toFile(join(look, `${name}-${what}.png`)); };
      await draw('side', nz, ny, (x, y) => g.d[(k * ny + y) * nz + x]); await draw('foot', nz, nx, (x, y) => g.d[(y * ny + at) * nz + x]);
    }
  }
  const W = Math.max(...all.map(g => g.n[2])), head = [1, all.length, ...all.flatMap(g => [Math.round(g.step * 1000), ...g.n, ...g.lo.map(v => Math.round(v * 1000) + 32768)])], top = Math.ceil(head.length * 2 / W), H = top + all.reduce((s, g) => s + g.n[0] * g.n[1], 0), out = Buffer.alloc(W * H); head.forEach((v, i) => out.writeUInt16BE(v, i * 2));
  let row = top; for (const { n: [nx, ny, nz], d } of all) for (let r = 0; r < nx * ny; r++, row++) for (let z = 0; z < nz; z++) out[row * W + z] = code(d[r * nz + z]);
  const png = await sharp(out, { raw: { width: W, height: H, channels: 1 } }).toColourspace('b-w').png({ compressionLevel: 9, adaptiveFiltering: true, palette: false }).toBuffer();
  writeFileSync(join(root, 'public/assets/world/nature.png'), png); console.log(`nature.png: ${(png.length / 1024).toFixed(0)} kB for ${(out.length / 1024).toFixed(0)} kB of numbers`);
}
