/** Makes the exported models small and quick to draw, without a visible difference: 16-bit positions and texture coordinates, two-number normals,
 *  8-bit tangents, colours and weights, 16-bit indices where they fit, and vertices and triangles in the order graphics cards like.
 *  The extras `dk_o`, `dk_s` (offset, size) and `dk_oct` tell the loader (src/engine/files.ts) how to read them back. */
import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { MeshoptEncoder } from 'meshoptimizer';

const COMP = { 5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array }, SIZE = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };

/** Splits a .glb into its JSON and binary part, and puts it together again. */
export function openGlb(b) { const n = b.readUInt32LE(12), j = JSON.parse(b.subarray(20, 20 + n).toString('utf8')); return { j, bin: b.subarray(28 + n, 28 + n + (20 + n < b.length ? b.readUInt32LE(20 + n) : 0)) }; }
export function makeGlb(j, bin) {
  const text = Buffer.from(JSON.stringify(j)), a = Buffer.concat([text, Buffer.alloc((4 - (text.length & 3)) & 3, 32)]), b = Buffer.concat([bin, Buffer.alloc((4 - (bin.length & 3)) & 3)]), head = Buffer.alloc(20), mid = Buffer.alloc(8);
  head.writeUInt32LE(0x46546c67, 0); head.writeUInt32LE(2, 4); head.writeUInt32LE(28 + a.length + b.length, 8); head.writeUInt32LE(a.length, 12); head.writeUInt32LE(0x4e4f534a, 16); mid.writeUInt32LE(b.length, 0); mid.writeUInt32LE(0x004e4942, 4); return Buffer.concat([head, a, mid, b]);
}
const oct = (x, y, z) => { const s = 1 / (Math.abs(x) + Math.abs(y) + Math.abs(z) || 1); let a = x * s, b = z * s; if (y < 0) { const t = a; a = (1 - Math.abs(b)) * (a < 0 ? -1 : 1); b = (1 - Math.abs(t)) * (b < 0 ? -1 : 1); } return [a, b]; };

export async function pack({ j, bin }) {
  await MeshoptEncoder.ready;
  const read = i => { const a = j.accessors[i], v = j.bufferViews[a.bufferView], A = COMP[a.componentType], k = SIZE[a.type], n = a.count * k, o = (v.byteOffset ?? 0) + (a.byteOffset ?? 0), w = A.BYTES_PER_ELEMENT, st = v.byteStride && v.byteStride !== k * w ? v.byteStride : 0, out = new A(n); if (!st) Buffer.from(out.buffer).set(bin.subarray(o, o + n * w)); else for (let e = 0; e < a.count; e++) Buffer.from(out.buffer, e * k * w, k * w).set(bin.subarray(o + e * st, o + e * st + k * w)); return out; };
  const floats = i => { const a = j.accessors[i], d = read(i); if (d instanceof Float32Array) return d; const m = !a.normalized ? 1 : { 5120: 127, 5121: 255, 5122: 32767, 5123: 65535 }[a.componentType]; return Float32Array.from(d, x => x / m); };
  const views = [], accessors = [], chunks = []; let at = 0; const view = (d, extra = {}) => { const b = Buffer.from(d.buffer, d.byteOffset, d.byteLength), pad = (4 - (b.length & 3)) & 3; views.push({ buffer: 0, byteOffset: at, byteLength: b.length, ...extra }); chunks.push(b, Buffer.alloc(pad)); at += b.length + pad; return views.length - 1; };
  const put = (d, type, componentType, o = {}) => { accessors.push({ bufferView: view(d), componentType, count: d.length / SIZE[type], type, ...o }); return accessors.length - 1; };
  const moved = new Map(), keep = i => { if (!moved.has(i)) { const a = { ...j.accessors[i] }, d = read(i); delete a.byteOffset; a.bufferView = view(d); accessors.push(a); moved.set(i, accessors.length - 1); } return moved.get(i); };

  for (const m of j.meshes ?? []) for (const p of m.primitives) {
    const A = p.attributes, count = j.accessors[A.POSITION].count; let idx = p.indices === undefined ? Uint32Array.from({ length: count }, (_, i) => i) : Uint32Array.from(read(p.indices));
    const [remap, used] = MeshoptEncoder.reorderMesh(idx, true, true), gather = (d, k) => { const o = new d.constructor(used * k); for (let i = 0; i < count; i++) if (remap[i] !== 0xffffffff) for (let c = 0; c < k; c++) o[remap[i] * k + c] = d[i * k + c]; return o; };
    const grid = (d, k, o = {}) => { const lo = Array(k).fill(Infinity), hi = Array(k).fill(-Infinity); d.forEach((x, i) => { lo[i % k] = Math.min(lo[i % k], x); hi[i % k] = Math.max(hi[i % k], x); }); const s = lo.map((x, c) => hi[c] - x || 1); return put(Uint16Array.from(d, (x, i) => Math.round((x - lo[i % k]) / s[i % k] * 65535)), k === 3 ? 'VEC3' : 'VEC2', 5123, { normalized: true, extras: { dk_o: lo, dk_s: s }, ...o }); };
    const out = { POSITION: grid(gather(floats(A.POSITION), 3), 3) };
    if (A.NORMAL !== undefined) { const n = gather(floats(A.NORMAL), 3), o = new Int16Array(used * 2); for (let i = 0; i < used; i++) { const [a, b] = oct(n[i * 3], n[i * 3 + 1], n[i * 3 + 2]); o[i * 2] = Math.round(a * 32767); o[i * 2 + 1] = Math.round(b * 32767); } out.NORMAL = put(o, 'VEC2', 5122, { normalized: true, extras: { dk_oct: 1 } }); }
    if (A.TANGENT !== undefined) out.TANGENT = put(Int8Array.from(gather(floats(A.TANGENT), 4), x => Math.max(-127, Math.min(127, Math.round(x * 127)))), 'VEC4', 5120, { normalized: true });
    if (A.TEXCOORD_0 !== undefined) out.TEXCOORD_0 = grid(gather(floats(A.TEXCOORD_0), 2), 2);
    if (A.COLOR_0 !== undefined) { const k = SIZE[j.accessors[A.COLOR_0].type]; out.COLOR_0 = put(Uint8Array.from(gather(floats(A.COLOR_0), k), x => Math.max(0, Math.min(255, Math.round(x * 255)))), k === 3 ? 'VEC3' : 'VEC4', 5121, { normalized: true }); }
    if (A.JOINTS_0 !== undefined) { out.JOINTS_0 = put(Uint8Array.from(gather(read(A.JOINTS_0), 4)), 'VEC4', 5121); const w = gather(floats(A.WEIGHTS_0), 4), o = new Uint8Array(w.length); for (let i = 0; i < used; i++) { let sum = 0, left = 255, big = 0; for (let c = 0; c < 4; c++) { sum += w[i * 4 + c]; if (w[i * 4 + c] > w[i * 4 + big]) big = c; } for (let c = 0; c < 4; c++) { const x = Math.round(w[i * 4 + c] / (sum || 1) * 255); o[i * 4 + c] = x; left -= x; } o[i * 4 + big] += left; } out.WEIGHTS_0 = put(o, 'VEC4', 5121, { normalized: true }); }
    p.attributes = out; p.indices = used <= 65535 ? put(Uint16Array.from(idx), 'SCALAR', 5123) : put(idx, 'SCALAR', 5125);
  }
  for (const s of j.skins ?? []) if (s.inverseBindMatrices !== undefined) s.inverseBindMatrices = keep(s.inverseBindMatrices);
  for (const a of j.animations ?? []) for (const s of a.samplers) { s.input = keep(s.input); s.output = keep(s.output); }
  for (const im of j.images ?? []) if (im.bufferView !== undefined) { const v = j.bufferViews[im.bufferView]; im.bufferView = view(bin.subarray(v.byteOffset ?? 0, (v.byteOffset ?? 0) + v.byteLength)); }
  j.accessors = accessors; j.bufferViews = views; j.buffers = [{ byteLength: at }]; return { j, bin: Buffer.concat(chunks) };
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const dir = process.argv[2]; if (!dir) { console.error('usage: node tools/pack-models.mjs <folder with .glb files, changed in place>'); process.exit(1); }
  let before = 0, after = 0; for (const f of readdirSync(dir).filter(x => x.endsWith('.glb'))) { const p = join(dir, f), b = readFileSync(p), g = openGlb(b); if (g.j.asset?.extras?.dk_packed) continue; const d = await pack(g); d.j.asset = { ...d.j.asset, extras: { ...d.j.asset?.extras, dk_packed: 1 } }; const o = makeGlb(d.j, d.bin); writeFileSync(p, o); before += b.length; after += o.length; }
  console.log(`models ${(before / 1048576).toFixed(1)} MB -> ${(after / 1048576).toFixed(1)} MB`);
}
