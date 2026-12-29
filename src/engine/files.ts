/** Downloads with one honest progress value, and decoders for the few formats the game uses. */
import type { Chores } from './chores.ts';

export interface Files {
  has(path: string): boolean;
  bytes(path: string): Promise<ArrayBuffer>;
  json<T>(path: string): Promise<T>;
  /** Everything requested so far, 0..1, by bytes. */
  progress(): number;
  url(path: string): string;
  /** Nobody looks at the progress any more: from now on files come in one piece, which the page does not have to put together. */ quiet?: boolean;
}

/** `manifest.json` (made by tools/manifest.mjs) lists path -> bytes, so progress is known before the first byte arrives. From our own server it is
 *  path -> [bytes, version]: with the version in its address a file may be kept for good, because a changed one has another address.
 *  Whoever knows the versions must not be old itself, so the list is always asked for again, whatever a proxy wrote on it. */
export async function openFiles(base: string): Promise<Files> {
  const list: Record<string, number | [number, string]> = await fetch(`${base}manifest.json`, { cache: 'no-cache' }).then(r => (r.ok ? r.json() : {}), () => ({}));
  const entry = (p: string) => { const e = list[p] ?? 0; return typeof e === 'number' ? [e, ''] as const : e; }, url = (p: string) => { const [, v] = entry(p); return base + p + (v && `?v=${v}`); };
  const got = new Map<string, { n: number; of: number }>(), known = Object.keys(list).length > 0;
  let queue = 0, quiet = false; const waiting: (() => void)[] = [];
  const slot = async () => { if (queue >= 8) await new Promise<void>(r => waiting.push(r)); queue++; };
  const free = () => { queue--; waiting.shift()?.(); };
  const bytes = async (path: string) => {
    const e = { n: 0, of: entry(path)[0] }; got.set(path, e); await slot();
    try {
      for (let attempt = 0; ; attempt++) {
        try {
          const r = await fetch(url(path)); if (!r.ok) throw new Error(`${path}: ${r.status}`);
          if (!r.body || quiet) { const b = await r.arrayBuffer(); e.n = e.of = b.byteLength; return b; }
          e.of ||= Number(r.headers.get('content-length')) || 0;
          const parts: Uint8Array[] = [], rd = r.body.getReader(); e.n = 0;
          for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); e.n += value.length; }
          const out = new Uint8Array(e.n); let at = 0; for (const p of parts) { out.set(p, at); at += p.length; }
          e.of = e.n; return out.buffer;
        } catch (err) { if (attempt >= 2) throw err; await new Promise(r => setTimeout(r, 400 * 3 ** attempt)); }
      }
    } finally { free(); }
  };
  return {
    has: p => !known || p in list, bytes, url, get quiet() { return quiet; }, set quiet(on) { quiet = on; },
    json: async p => JSON.parse(new TextDecoder().decode(await bytes(p))),
    progress() { let n = 0, of = 0; for (const e of got.values()) { n += Math.min(e.n, e.of || e.n); of += e.of || e.n; } return of ? n / of : 0; },
  };
}

/** A file that is neither text nor picture, `.wasm` or `.bin`. Hosted pages serve no such files: there the same bytes come as lines of text, see tools/build-artifact.mjs. */
export async function plainBytes(f: Pick<Files, 'has' | 'bytes' | 'json'>, path: string, kind: 'wasm' | 'bin'): Promise<ArrayBuffer> {
  if (f.has(`${path}.${kind}`) || !f.has(`${path}.json`)) return f.bytes(`${path}.${kind}`);
  const lines = (await f.json<string[]>(`${path}.json`)), room = new Uint8Array(lines.reduce((n, l) => n + l.length * 0.75, 0)); let at = 0;
  // every line stands for itself; now and then a pause, somebody may be riding meanwhile
  for (let k = 0; k < lines.length; k++) { const s = atob(lines[k]); for (let i = 0; i < s.length; i++) room[at++] = s.charCodeAt(i); if (k % 250 === 249) await new Promise(ok => setTimeout(ok)); } return room.buffer.slice(0, at);
}

/** Grey, RGB or RGBA PNG with 8 or 16 bits per channel. Browsers cut 16-bit files down to 8 bits and may damage colour under zero alpha, this does neither. */
export async function decodePng(buf: ArrayBuffer): Promise<{ w: number; h: number; ch: number; data: Uint8Array | Uint16Array }> {
  const d = new DataView(buf), b = new Uint8Array(buf), idat: Uint8Array[] = []; let at = 8, w = 0, h = 0, bits = 0, type = 0, lace = 0;
  while (at < b.length) {
    const len = d.getUint32(at), id = String.fromCharCode(...b.subarray(at + 4, at + 8)), p = at + 8;
    if (id === 'IHDR') { w = d.getUint32(p); h = d.getUint32(p + 4); bits = b[p + 8]; type = b[p + 9]; lace = b[p + 12]; }
    else if (id === 'IDAT') idat.push(b.subarray(p, p + len)); else if (id === 'IEND') break;
    at = p + len + 4;
  }
  const ch = ({ 0: 1, 2: 3, 4: 2, 6: 4 } as Record<number, number>)[type];
  if (!ch || lace || (bits !== 8 && bits !== 16)) throw new Error(`png: unsupported type ${type}, ${bits} bits`);
  const raw = new Uint8Array(await new Response(new Blob(idat as BlobPart[]).stream().pipeThrough(new DecompressionStream('deflate'))).arrayBuffer());
  const bpp = ch * bits / 8, row = w * bpp, out = new Uint8Array(row * h);
  for (let y = 0, s = 0; y < h; y++) {
    const f = raw[s++], o = y * row, up = o - row;
    if (f === 0) out.set(raw.subarray(s, s + row), o);
    else for (let x = 0; x < row; x++) {
      const v = raw[s + x], a = x >= bpp ? out[o + x - bpp] : 0, u = y ? out[up + x] : 0;
      if (f === 1) out[o + x] = v + a; else if (f === 2) out[o + x] = v + u; else if (f === 3) out[o + x] = v + ((a + u) >> 1);
      else { const c = x >= bpp && y ? out[up + x - bpp] : 0, q = a + u - c, pa = Math.abs(q - a), pb = Math.abs(q - u), pc = Math.abs(q - c); out[o + x] = v + (pa <= pb && pa <= pc ? a : pb <= pc ? u : c); }
    }
    s += row;
  }
  if (bits === 8) return { w, h, ch, data: out };
  const o16 = new Uint16Array(w * h * ch); for (let i = 0; i < o16.length; i++) o16[i] = (out[i * 2] << 8) | out[i * 2 + 1];
  return { w, h, ch, data: o16 };
}

/* ---------- glTF ---------- */

export interface Accessor { data: Float32Array | Uint32Array | Uint16Array | Uint8Array | Int8Array | Int16Array; size: number; normalized: boolean; count: number }
export interface GPrim { attrs: Record<string, Accessor>; indices: Uint32Array; material: number }
export interface GNode { name: string; mesh: number; skin: number; parent: number; children: number[]; t: number[]; r: number[]; s: number[] }
export interface GMaterial {
  name: string; shader: string; tint: boolean; color: number[]; rough: number; metal: number; emissive: number[]; cutout: boolean; twoSided: boolean; normalScale: number;
  base: number; normal: number; orm: number; emit: number;      // image indices, -1 = none
  extras: Record<string, unknown>;
}
export interface GChannel { node: number; path: 'translation' | 'rotation' | 'scale'; times: Float32Array; values: Float32Array; step: boolean }
export interface Gltf {
  nodes: GNode[]; meshes: { name: string; prims: GPrim[] }[]; materials: GMaterial[]; images: (() => Promise<ImageBitmap>)[];
  skins: { joints: number[]; inverseBind: Float32Array }[]; animations: { name: string; duration: number; channels: GChannel[] }[];
}
const SIZE: Record<string, number> = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };
const TYPE = { 5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array } as const;

/** Reads binary .glb, or .gltf with one embedded buffer and images beside the file. `chores`: other things go on meanwhile, so its numbers are unpacked in slices. */
export async function parseGltf(files: Files, path: string, chores?: Pick<Chores, 'turn'>): Promise<Gltf> {
  const buf = await files.bytes(path); await chores?.turn(); const dir = path.slice(0, path.lastIndexOf('/') + 1), head = new DataView(buf);
  let j: any, bin: Uint8Array;
  if (head.getUint32(0, true) === 0x46546c67) {
    const n = head.getUint32(12, true); j = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, n)));
    bin = new Uint8Array(buf, 20 + n + 8, 20 + n < buf.byteLength ? head.getUint32(20 + n, true) : 0);
  } else {
    j = JSON.parse(new TextDecoder().decode(buf)); const uri: string = j.buffers[0].uri;
    const s = atob(uri.slice(uri.indexOf(',') + 1)); bin = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) bin[i] = s.charCodeAt(i);
  }
  const acc = (i: number): Accessor => {
    const a = j.accessors[i], v = j.bufferViews[a.bufferView] ?? { byteOffset: 0 }, A = TYPE[a.componentType as keyof typeof TYPE], size = SIZE[a.type];
    const start = bin.byteOffset + (v.byteOffset ?? 0) + (a.byteOffset ?? 0), n = a.count * size, stride = v.byteStride ?? 0, tight = size * A.BYTES_PER_ELEMENT;
    let data;
    if (a.bufferView === undefined) data = new A(n); else if (a.extras?.dk_d) data = walk(new Uint8Array(bin.buffer, start, n * A.BYTES_PER_ELEMENT), new A(n), size);
    else if (stride && stride !== tight) { data = new A(n); const src = new DataView(bin.buffer, start), g = ({ 1: 'getUint8', 2: 'getUint16', 4: A === Float32Array ? 'getFloat32' : 'getUint32' } as const)[A.BYTES_PER_ELEMENT as 1 | 2 | 4]; for (let k = 0; k < a.count; k++) for (let c = 0; c < size; c++) data[k * size + c] = (src as any)[g](k * stride + c * A.BYTES_PER_ELEMENT, true); }
    else { const B = A as unknown as new (b: ArrayBufferLike, o: number, n: number) => Accessor['data']; data = start % A.BYTES_PER_ELEMENT ? new B(bin.buffer.slice(start, start + n * A.BYTES_PER_ELEMENT), 0, n) : new B(bin.buffer, start, n); }
    // written by tools/pack-models.mjs: values on a 16-bit grid, normals as two numbers
    const x = a.extras; if (x?.dk_s) { const o = new Float32Array(n); for (let k = 0; k < n; k++) o[k] = data[k] / 65535 * x.dk_s[k % size] + x.dk_o[k % size]; return { data: o, size, normalized: false, count: a.count }; }
    if (x?.dk_oct) { const o = new Float32Array(a.count * 3); for (let k = 0; k < a.count; k++) o.set(unfold(data[k * 2] / 32767, data[k * 2 + 1] / 32767), k * 3); return { data: o, size: 3, normalized: false, count: a.count }; }
    return { data, size, normalized: !!a.normalized, count: a.count };
  };
  const tex = (t: any) => (t ? (j.textures[t.index].extensions?.EXT_texture_webp?.source ?? j.textures[t.index].source) : -1);
  const image = (im: any) => async () => {
    const blob = im.uri ? new Blob([await files.bytes(dir + im.uri)], { type: im.mimeType ?? (im.uri.endsWith('.webp') ? 'image/webp' : im.uri.endsWith('.png') ? 'image/png' : 'image/jpeg') })
      : new Blob([bin.subarray(j.bufferViews[im.bufferView].byteOffset ?? 0, (j.bufferViews[im.bufferView].byteOffset ?? 0) + j.bufferViews[im.bufferView].byteLength) as BlobPart], { type: im.mimeType });
    return createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  };
  const nodes: GNode[] = (j.nodes ?? []).map((n: any) => ({ name: n.name ?? '', mesh: n.mesh ?? -1, skin: n.skin ?? -1, parent: -1, children: n.children ?? [], t: n.translation ?? [0, 0, 0], r: n.rotation ?? [0, 0, 0, 1], s: n.scale ?? [1, 1, 1] }));
  nodes.forEach((n, i) => n.children.forEach(c => { nodes[c].parent = i; }));
  const meshes: Gltf['meshes'] = []; for (const m of j.meshes ?? []) {
    const prims: GPrim[] = []; for (const p of m.primitives) {
      const attrs: Record<string, Accessor> = {}; for (const k in p.attributes) { await chores?.turn(); attrs[k] = acc(p.attributes[k]); }
      const n = attrs.POSITION.count; let indices: Uint32Array; await chores?.turn();
      if (p.indices === undefined) { indices = new Uint32Array(n); for (let i = 0; i < n; i++) indices[i] = i; } else indices = Uint32Array.from(acc(p.indices).data);
      prims.push({ attrs, indices, material: p.material ?? -1 });
    } meshes.push({ name: m.name ?? '', prims });
  }
  return {
    nodes, meshes,
    materials: (j.materials ?? []).map((m: any) => {
      const p = m.pbrMetallicRoughness ?? {}, x = m.extras ?? {};
      return {
        name: m.name ?? '', shader: String(x.dk_shader ?? 'standard'), tint: !!x.dk_tint, extras: x, color: p.baseColorFactor ?? [1, 1, 1, 1], rough: p.roughnessFactor ?? 1, metal: p.metallicFactor ?? 1,
        emissive: (m.emissiveFactor ?? [0, 0, 0]).map((e: number) => e * (m.extensions?.KHR_materials_emissive_strength?.emissiveStrength ?? 1)), cutout: m.alphaMode === 'MASK' || x.dk_shader === 'foliage', twoSided: !!m.doubleSided, normalScale: m.normalTexture?.scale ?? 1,
        base: tex(p.baseColorTexture), normal: tex(m.normalTexture), orm: tex(p.metallicRoughnessTexture), emit: tex(m.emissiveTexture),
      } satisfies GMaterial;
    }),
    images: (j.images ?? []).map(image),
    skins: (j.skins ?? []).map((s: any) => ({ joints: s.joints, inverseBind: acc(s.inverseBindMatrices).data as Float32Array })),
    animations: (j.animations ?? []).map((a: any) => {
      let duration = 0;
      const channels = a.channels.filter((c: any) => c.target.path !== 'weights').map((c: any) => {
        const s = a.samplers[c.sampler], times = acc(s.input).data as Float32Array; duration = Math.max(duration, times[times.length - 1]);
        return { node: c.target.node, path: c.target.path, times, values: toFloat(acc(s.output)), step: s.interpolation === 'STEP' };
      });
      return { name: a.name ?? '', duration, channels };
    }),
  };
}

/** Written by tools/build-phone.mjs, because archives pack it far smaller: column by column only the step from the value before (0, -1, 1, -2 … as 0, 1, 2, 3 …), all low bytes ahead of the high ones. */
function walk<T extends Accessor['data']>(b: Uint8Array, out: T, size: number): T {
  const n = out.length / size, two = out.BYTES_PER_ELEMENT === 2;
  for (let c = 0, at = 0; c < size; c++, at += two ? 2 * n : n) for (let k = 0, v = 0, o = c; k < n; k++, o += size) { const z = two ? b[at + k] | (b[at + n + k] << 8) : b[at + k]; out[o] = v += (z >>> 1) ^ -(z & 1); }
  return out;
}
/** Direction from its two octahedral numbers. */
function unfold(a: number, b: number): [number, number, number] { let x = a, z = b; const y = 1 - Math.abs(a) - Math.abs(b); if (y < 0) { x = (1 - Math.abs(b)) * (a < 0 ? -1 : 1); z = (1 - Math.abs(a)) * (b < 0 ? -1 : 1); } const l = 1 / (Math.hypot(x, y, z) || 1); return [x * l, y * l, z * l]; }

/** Integer accessors to floats, honouring `normalized`. */
export function toFloat(a: Accessor): Float32Array {
  if (a.data instanceof Float32Array) return a.data;
  const k = !a.normalized ? 1 : a.data instanceof Uint8Array ? 1 / 255 : a.data instanceof Uint16Array ? 1 / 65535 : a.data instanceof Int8Array ? 1 / 127 : 1 / 32767;
  const o = new Float32Array(a.data.length); for (let i = 0; i < o.length; i++) o[i] = Math.max(-1e9, a.data[i] * k); return o;
}
