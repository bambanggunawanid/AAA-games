/** Models: every GLB goes into one vertex and one index buffer; materials become bind groups; LODs are index ranges. */
import { type Gpu, type Slot, U, bind, buffer, layout } from './gpu.ts';
import { type Accessor, type Files, type GMaterial, type GNode, type Gltf, decodePng, parseGltf, toFloat } from './files.ts';
import { type Coarse, type Light, lightened, readCoarse } from './coarse.ts';
import type { TextureBank, TexKind } from './textures.ts';
import type { V3 } from './math.ts';
import { type Chores, createChores } from './chores.ts';
import { MODEL } from './wgsl/gbuffer.ts';
import { createBook } from './gl/pieces.ts';
import type { Place } from './gl/shelf.ts';

export const MATERIAL_SLOTS: Slot[] = ['uniform', 'tex', 'tex', 'tex'];
export interface Material { name: string; group: GPUBindGroup; cutout: boolean; twoSided: boolean; glass: boolean; rock: boolean; foliage: boolean; /** Neither leaves in the wind nor cheering people: its vertices need nothing of the material. */ still: boolean; order: number; /** With WebGL its number in gl/pieces.ts, and the textures that hold its pictures. */ number?: number; tex?: readonly GPUTexture[] }
/** `mesh`, `part`: with WebGL the number of its level of its model, and which part of it this is, see gl/pieces.ts. */
export interface Prim { first: number; count: number; base: number; mat: Material; mesh?: number; part?: number }
/** `casts`: what throws the shadow. Parts that need no picture for that are one draw, whatever they are made of. */
export interface Lod { prims: Prim[]; casts: Prim[]; tris: number }
export interface Model { name: string; file: string; lods: Lod[]; center: V3; radius: number; min: V3; max: V3; pivot: V3; node: number; /** In the light way, from coarse.ts: how many metres each level lies beside the finest one of the file. */ miss?: readonly number[] }

/** Where a model file lies in this build: hosted pages carry them as .gltf with their pictures beside them. */
export const modelPath = (files: Pick<Files, 'has'>, file: string): string | undefined => [`models/${file}.glb`, `models/${file}.gltf`].find(p => files.has(p));

export interface Library {
  models: Map<string, Model>;                     // "oak_a", "wagon", "wagon/wheel_fl" ...
  gltf: Map<string, Gltf>;                        // by file name without extension, kept for skins and animations
  /** `fine`: the materials that deserve `maxTexture`, all others and every roughness picture get half of it. */
  /** `cut`: the same as `maxTexture` for pictures with holes. Small ones lose thin stems and blades, and then the tree stands there without its trunk. */
  /** `shrink`: pictures are made small before they reach the graphics chip, for devices with little memory. */
  add(file: string, o?: { maxTexture?: number; keep?: boolean; fine?: RegExp; cut?: number; shrink?: boolean }): Promise<Gltf | null>;
  /** Asks for the levels of the light way (coarse.ts). Whatever is added with `shrink` waits for them and takes its share; without the file everything stays as it is. */
  coarse(path: string): void;
  /** Uploads what has been added since the last call. What was added while the game runs is there already: nobody sees a model before all of it is on the card. */
  flush(): void;
  vertices(): GPUBuffer; skins(): GPUBuffer; indices(): GPUBuffer;
  /** Grows whenever these buffers are replaced by larger ones: whoever has recorded draws must record them again. */
  readonly version: number;
  layout: GPUBindGroupLayout;
  /** With WebGL: which corner belongs to what, see gl/pieces.ts. */ readonly pages: GPUBuffer | null;
  /** Share of the usual room for models that come later: with little memory there will be few of them. */
  spare: number;
}

const STRIDE = 32;
export const VERTEX_LAYOUT: GPUVertexBufferLayout = {
  arrayStride: STRIDE, attributes: [
    { shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'snorm16x2' }, { shaderLocation: 2, offset: 16, format: 'unorm10-10-10-2' },
    { shaderLocation: 3, offset: 20, format: 'float32x2' }, { shaderLocation: 4, offset: 28, format: 'unorm8x4' }],
};
export const SKIN_LAYOUT: GPUVertexBufferLayout = { arrayStride: 8, attributes: [{ shaderLocation: 6, offset: 0, format: 'uint8x4' }, { shaderLocation: 7, offset: 4, format: 'unorm8x4' }] };
/** With WebGL joints and weights stand right behind the corner they belong to, in a buffer of their own that `skins` gives. */
const BONES = STRIDE + 8, BONE_LAYOUT: GPUVertexBufferLayout = { arrayStride: BONES, attributes: [...VERTEX_LAYOUT.attributes, ...[...SKIN_LAYOUT.attributes].map(a => ({ ...a, offset: a.offset + STRIDE }))] }, ID_LAYOUT: GPUVertexBufferLayout = { arrayStride: 4, stepMode: 'instance', attributes: [{ shaderLocation: 5, offset: 0, format: 'uint32' }] };
/** What a pipeline reads for things that stand still, that move, or that have bones. With WebGL the shader finds out by itself which thing it draws (gl/pieces.ts). */
export const cornersOf = (g: Gpu, kind: 'inst' | 'dyn' | 'skin'): GPUVertexBufferLayout[] => (g.gl ? [kind === 'skin' ? BONE_LAYOUT : VERTEX_LAYOUT] : [VERTEX_LAYOUT, ...(kind === 'inst' ? [ID_LAYOUT] : kind === 'skin' ? [SKIN_LAYOUT] : [])]);

/** Where in its picture a plant keeps the cards that stand for it far away: left, top, right, bottom, from 0 to 1. */
export function farCards(src: Pick<Gltf, 'nodes' | 'meshes' | 'materials'>, m: GMaterial): [number, number, number, number] | null {
  const at: [number, number, number, number] = [1, 1, 0, 0], own = src.materials.indexOf(m); for (const n of src.nodes) if (n.mesh >= 0 && /_LOD3$/.test(n.name)) for (const p of src.meshes[n.mesh].prims) { const uv = p.attrs.TEXCOORD_0 && toFloat(p.attrs.TEXCOORD_0); if (!uv || p.material !== own) continue; for (let i = 0; i < uv.length; i++) { const k = i & 1; at[k] = Math.min(at[k], uv[i]); at[k + 2] = Math.max(at[k + 2], uv[i]); } }
  return at[2] > at[0] && at[0] >= 0 && at[1] >= 0 && at[2] <= 1 && at[3] <= 1 ? at : null;
}

/** `chores`: once the game runs, what is still to come is unpacked and sent to the card in slices. */
export function createLibrary(g: Gpu, files: Files, tex: TextureBank, chores: Chores = createChores()): Library {
  const models = new Map<string, Model>(), gltf = new Map<string, Gltf>(), book = g.gl ? createBook(g, MATERIAL_SLOTS) : null, ml = book?.layout ?? layout(g, 'material', MATERIAL_SLOTS); let lighter: Promise<Coarse | null> = Promise.resolve(null);
  /** One big buffer each for corners, joints and triangles. It keeps some room, so that models which come later are only appended. */
  interface Heap { buf: GPUBuffer | null; used: number; add: Uint8Array[]; room: number; label: string; usage: number }
  const heap = (label: string, usage: number, room: number): Heap => ({ buf: null, used: 0, add: [], room, label, usage: usage | U.copyDst | U.copySrc }), V = heap('vertices', U.vertex, (book ? 19 : 26) << 20), K = heap('skin weights', U.vertex, (book ? 9 : 7) << 20), I = heap('indices', U.index, 10 << 20);              // room for all that comes after the title, so that nothing is made twice
  let nv = 0, ni = 0, nk = 0, dirty = false, version = 0, spare = 1;
  /** The same in slices, a quarter of a megabyte in a picture. */
  async function settleSlowly(h: Heap): Promise<void> { const all = h.add; let left = all.reduce((n, x) => n + x.length, 0); h.add = []; for (const x of all) for (let at = 0; at < x.length; at += 262144) { await chores.whole(); const piece = x.subarray(at, at + 262144); h.add.push(piece); settle(h, left -= piece.length); } }
  /** Corners are counted through, so only one file at a time may add some, however many are on their way. */
  let row: Promise<unknown> = Promise.resolve(); const alone = <A,>(f: () => Promise<A>): Promise<A> => { const p = row.then(f); row = p.catch(() => { /* whoever waits for it hears that */ }); return p; };
  function settle(h: Heap, still = 0): void {
    const more = h.add.reduce((n, x) => n + x.length, 0); if (!more) return;
    if (!h.buf || h.used + more + still > h.buf.size) {
      const old = h.buf, size = Math.ceil((h.used + more + still + h.room * spare) / 4) * 4; h.buf = g.device.createBuffer({ label: h.label, size, usage: h.usage }); version++;
      if (old) { const e = g.device.createCommandEncoder(); e.copyBufferToBuffer(old, 0, h.buf, 0, h.used); g.queue.submit([e.finish()]); old.destroy(); }
    }
    for (const x of h.add) { g.queue.writeBuffer(h.buf, h.used, x.buffer as ArrayBuffer, x.byteOffset, x.length); h.used += x.length; } h.add = [];
  }

  async function material(m: GMaterial | undefined, src: Gltf, file: string, max: number, shared: Map<string, Promise<GPUTexture | Place>>, fine?: RegExp, shrink = false, cut?: number): Promise<Material> {
    const load = (i: number, kind: TexKind, none: GPUTexture | null) => {                       // materials of one file may share an image
      if (i < 0) return none; const key = `${i} ${kind}`; let t = shared.get(key);
      const most = cut && kind === 'color-cut' ? cut : fine && (kind === 'data' || !fine.test(m!.name)) ? max / 2 : max;
      if (!t) shared.set(key, t = src.images[i]().then(async im => {
        const k = most / Math.max(im.width, im.height); if (shrink && k < 1) { const big = im; im = await createImageBitmap(big, { resizeWidth: Math.max(4, Math.round(big.width * k)), resizeHeight: Math.max(4, Math.round(big.height * k)), resizeQuality: 'medium', premultiplyAlpha: 'none', colorSpaceConversion: 'none' }); big.close(); }
        const cards = kind === 'color-cut' ? farCards(src, m!) : null, name = `${file}/${m!.name}/${kind}`, o = !book ? (await chores.whole(), tex.upload(im, kind, name, most, cards)) : chores.gentle ? await tex.shelveSlowly(im, kind, name, chores, cards) : tex.shelve(im, kind, name, most, cards); im.close(); return o;
      })); return t;
    };
    const mm: GMaterial = m ?? { name: 'default', shader: 'standard', tint: false, color: [0.6, 0.6, 0.6, 1], rough: 0.8, metal: 0, emissive: [0, 0, 0], cutout: false, twoSided: false, normalScale: 1, base: -1, normal: -1, orm: -1, emit: -1, extras: {} };
    const white = book ? null : tex.solid(255, 255, 255), flat = book ? null : tex.solid(128, 128, 255), s = mm.shader;
    const [a, n, o] = await Promise.all([load(mm.base, mm.cutout ? 'color-cut' : 'color', white), load(mm.normal, 'normal', flat), load(mm.orm, 'data', white)]);
    const id = s === 'foliage' ? MODEL.foliage : s === 'cloth' || s === 'crowd' ? MODEL.cloth : s === 'skin' ? MODEL.skin : s === 'paint' ? MODEL.paint : MODEL.standard, foliage = s === 'foliage';
    const u = new Float32Array([...mm.color.slice(0, 4), mm.rough, foliage ? 1 : mm.metal, mm.normalScale, id, ...(s === 'glow' ? [Number(mm.extras.dk_glow ?? 5), mm.extras.dk_night ? 1 : 0, 0] : [(mm.emissive[0] * 0.2126 + mm.emissive[1] * 0.7152 + mm.emissive[2] * 0.0722) / 0.7, 0, mm.extras.dk_ao || mm.name === 'bark' ? 1 : 0]),          // the last: vertex colour B holds the shade of corners and crowns
      mm.tint ? 1 : 0, mm.cutout ? 0.5 : 0, s === 'rock' ? 1 : 0, mm.normal < 0 ? 1 : 0, s === 'crowd' ? -1 : Number(mm.extras.dk_flutter ?? (s === 'cloth' ? 1 : 0))]);
    const own = book ? book.material(u, a as Place | null ?? tex.blank(), n as Place | null, o as Place | null) : { group: bind(g, ml, [buffer(g, `mat ${mm.name}`, u, U.uniform), a as GPUTexture, n as GPUTexture, o as GPUTexture], `${file}/${mm.name}`) };
    return { name: mm.name, ...own, cutout: mm.cutout, twoSided: mm.twoSided || foliage, glass: s === 'glass', rock: s === 'rock', foliage, still: !foliage && s !== 'crowd', order: mm.cutout ? 2 : 1 };
  }

  return {
    get spare() { return spare; }, set spare(k) { spare = k; }, models, gltf, layout: ml, pages: book?.pages ?? null, coarse(path) { if (files.has(path)) lighter = files.bytes(path).then(decodePng).then(readCoarse).catch(e => { console.warn(`no coarser levels: ${(e as Error).message}`); return null; }); }, vertices: () => V.buf!, skins: () => K.buf!, indices: () => I.buf!, get version() { return version; },
    async add(file, o = {}) {
      const path = modelPath(files, file); if (!path) return null;
      let src: Gltf; try { src = await parseGltf(files, path, chores); } catch (e) { console.warn(`model ${file} left out: ${(e as Error).message}`); return null; }
      const seen = new Map<string, Promise<GPUTexture | Place>>(), one = (m: GMaterial) => material(m, src, file, o.maxTexture ?? 4096, seen, o.fine, o.shrink, o.cut), mats: Material[] = []; if (o.shrink || chores.gentle) for (const m of src.materials) mats.push(await one(m)); else mats.push(...await Promise.all(src.materials.map(one))); const fallback = src.materials.length ? null : await material(undefined, src, file, 64, seen);
      // nobody sees a model before all of it is there
      const made = new Map<string, Model>(), baked = o.shrink ? await lighter : null, share = baked?.files[file], throws = new Map<string, Prim[]>(), shade = mats.find(m => !m.cutout && !m.glass && m.still) ?? mats[0];
      let own = src; if (share) try { await chores.turn(); own = lightened(src, share, baked!.steps); } catch (e) { console.warn(`${file} as it is: ${(e as Error).message}`); }
      await alone(async () => {
      for (const [at, node] of own.nodes.entries()) {
        if (node.mesh < 0) continue;
        const m = /^(.+?)_LOD(\d)$/.exec(node.name), body = own !== src && node.name.endsWith('_CAST'), name = m ? m[1] : body ? node.name.slice(0, -5) : `${file}/${node.name}`, lod = m ? +m[2] : 0, prims: Prim[] = [], min: V3 = [1e9, 1e9, 1e9], max: V3 = [-1e9, -1e9, -1e9]; let tris = 0;
        // solid parts first, glass last, all counted from the same vertex: then neighbours can be drawn together
        const parts = own.meshes[node.mesh].prims.map(p => ({ p, mat: body ? shade : p.material >= 0 ? mats[p.material] : (fallback ?? mats[0]) })), rank = (m: Material) => (m.glass ? 3 : m.order); parts.sort((a, b) => rank(a.mat) - rank(b.mat)); const from = nv, mesh = book?.mesh();
        for (const [part, { p, mat }] of parts.entries()) {
          const floats = async (a?: Accessor) => { await chores.turn(); return a && toFloat(a); };
          const P = p.attrs.POSITION.data as Float32Array, count = P.length / 3, N = await floats(p.attrs.NORMAL), Tn = await floats(p.attrs.TANGENT), UV = await floats(p.attrs.TEXCOORD_0), C = p.attrs.COLOR_0, CF = await floats(C), J = p.attrs.JOINTS_0?.data, W = await floats(p.attrs.WEIGHTS_0), bones = !!(J && W);
          const wide = book && bones ? BONES : STRIDE, room = book ? book.next(count) : count, buf = new ArrayBuffer(room * wide), put = corners(buf, P, N, Tn, UV, CF, C?.size ?? 0, wide / 4);
          for (let i = 0; i < count; i += 1024) { put(i, Math.min(count, i + 1024), min, max); if (chores.over) await chores.turn(); }
          const sk = new Uint8Array(book ? buf : new ArrayBuffer(count * 8)), step = book ? wide : 8, off = book ? STRIDE : 0;
          if (J && W) for (let i = 0; i < count; i++) {
            if (i % 256 === 255 && chores.over) await chores.turn(); const q = off + i * step; let sum = 0; for (let a = 0; a < 4; a++) sum += W[i * 4 + a]; let left = 255, big = 0;
            for (let a = 0; a < 4; a++) { sk[q + a] = J[i * 4 + a]; const w = Math.round(W[i * 4 + a] / (sum || 1) * 255); sk[q + 4 + a] = w; left -= w; if (W[i * 4 + a] > W[i * 4 + big]) big = a; }
            sk[q + 4 + big] += left;
          }
          // WebGL cannot begin to count at another vertex, so there every number counts from the first one of the buffer: of those with bones, or of all the others
          const zero = book ? 0 : from, more = book && bones ? nk : nv - zero, index = more ? p.indices.slice() : p.indices; await chores.turn(); if (more) for (let i = 0; i < index.length; i++) index[i] += more;
          prims.push({ first: ni, count: p.indices.length, base: zero, mat, mesh, part });
          if (book) { book.mark(more, count, bones, mesh!, mat.number!, part); (bones ? K : V).add.push(new Uint8Array(buf)); if (bones) nk += room; else nv += room; } else { V.add.push(new Uint8Array(buf)); K.add.push(sk); nk += count; nv += count; }
          I.add.push(new Uint8Array(index.buffer, index.byteOffset, index.byteLength)); ni += p.indices.length; tris += p.indices.length / 3; await chores.turn();
        }
        const casts = casters(prims); prims.sort((a, b) => a.mat.order - b.mat.order); if (body) { throws.set(name, casts); continue; }
        let model = made.get(name);
        if (!model) made.set(name, model = { name, file, lods: [], center: [0, 0, 0], radius: 0, min, max, pivot: pivotOf(own.nodes, at), node: at });
        model.lods[lod] = { prims, casts, tris };
        if (lod === 0 || !model.radius) { model.min = min; model.max = max; model.center = [0, 1, 2].map(a => (min[a] + max[a]) / 2) as V3; model.radius = Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) / 2; }
      }
      if (chores.gentle && V.buf) for (const h of [V, K, I]) await settleSlowly(h); });
      for (const m of made.values()) models.set(m.name, m); for (const m of made.values()) for (let l = 0; l < m.lods.length; l++) m.lods[l] ??= m.lods.find(Boolean)!; if (own !== src) lighten(made, share!.models, throws, src);
      dirty = true; if (o.keep) gltf.set(file, src.skins.length || src.animations.length ? src : { ...src, meshes: [], images: [] }); return src;          // of things without bones only the names and places are asked for later
    },
    flush() {
      if (!dirty) return; dirty = false; settle(V); settle(K); settle(I); book?.flush();
    },
  };
}

/** What the light way knows besides about models that have just come in: how rough each level is, and who throws which shadow. Wheels and trucks throw none where the body does it for them. */
function lighten(made: Map<string, Model>, light: Record<string, Light>, throws: Map<string, Prim[]>, src: Gltf): void {
  for (const [name, m] of made) {
    // others ask how large it is: as large as in the file
    const full = src.nodes.find(n => n.mesh >= 0 && (n.name === `${name}_LOD0` || `${m.file}/${n.name}` === name)); if (full && light[name]) { const lo: V3 = [1e9, 1e9, 1e9], hi: V3 = [-1e9, -1e9, -1e9]; for (const { attrs } of src.meshes[full.mesh].prims) { const P = attrs.POSITION.data; for (let i = 0; i < P.length; i += 3) for (let a = 0; a < 3; a++) { const x = P[i + a]; if (x < lo[a]) lo[a] = x; if (x > hi[a]) hi[a] = x; } } m.min = lo; m.max = hi; m.center = [0, 1, 2].map(a => (lo[a] + hi[a]) / 2) as V3; m.radius = Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2; }
    const own = throws.get(name.replace(/_near$/, '')), part = /^(.+)\/(wheel_|truck_)/.exec(name); m.miss = light[name]?.miss;
    if (own) m.lods = m.lods.map(l => ({ ...l, casts: own })); else if (part && (throws.has(part[1]) || (part[1] === 'board' && throws.has('deck')))) m.lods = m.lods.map(l => ({ ...l, casts: [] }));
    else if (m.miss && !m.lods.some(l => l.casts.some(p => p.mat.cutout))) m.lods = m.lods.map((l, i) => ({ ...l, casts: m.lods[Math.min(i + 1, m.lods.length - 1)].casts }));       // a shadow is a level coarser than what throws it. Not that of leaves, one sees every gap of it on the road
  }
}

/** Writes corners from one number to another as the card wants them (VERTEX_LAYOUT, `step` numbers for each), and widens the box around them. There are nearly a million of them on the way to the first ride and after it, so nothing is made for a single one. */
export function corners(out: ArrayBuffer, P: ArrayLike<number>, N?: ArrayLike<number> | null, T?: ArrayLike<number> | null, UV?: ArrayLike<number> | null, C?: ArrayLike<number> | null, size = 0, step = 8): (from: number, to: number, min: V3, max: V3) => void {
  const f = new Float32Array(out), s = new Int16Array(out), u = new Uint32Array(out), b = new Uint8Array(out), fine = (x: number) => Math.round(((x < -1 ? -1 : x > 1 ? 1 : x) * 0.5 + 0.5) * 1023);
  return (from, to, min, max) => {
    let x0 = min[0], y0 = min[1], z0 = min[2], x1 = max[0], y1 = max[1], z1 = max[2]; for (let i = from, q = from * step; i < to; i++, q += step) {
      const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2]; f[q] = x; f[q + 1] = y; f[q + 2] = z; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; if (z < z0) z0 = z; if (z > z1) z1 = z;
      let e = 0, g = 1; if (N) { const a = N[i * 3], c = N[i * 3 + 1], d = N[i * 3 + 2], m = 1 / (Math.abs(a) + Math.abs(c) + Math.abs(d) || 1); e = a * m; g = c * m; if (d < 0) { const h = (1 - Math.abs(g)) * (e >= 0 ? 1 : -1); g = (1 - Math.abs(e)) * (g >= 0 ? 1 : -1); e = h; } } s[q * 2 + 6] = Math.round(e * 32767); s[q * 2 + 7] = Math.round(g * 32767);
      u[q + 4] = T ? (fine(T[i * 4]) | (fine(T[i * 4 + 1]) << 10) | (fine(T[i * 4 + 2]) << 20) | ((T[i * 4 + 3] < 0 ? 0 : 3) << 30)) >>> 0 : FLAT; if (UV) { f[q + 5] = UV[i * 2]; f[q + 6] = UV[i * 2 + 1]; }
      const k = q * 4 + 28; if (C) for (let a = 0; a < 4; a++) b[k + a] = a < size ? Math.round(C[i * size + a] * 255) : 255; else { b[k] = b[k + 1] = 0; b[k + 2] = b[k + 3] = 255; }
    } min[0] = x0; min[1] = y0; min[2] = z0; max[0] = x1; max[1] = y1; max[2] = z1;
  };
}
/** A tangent for what has none: along x. */
const FLAT = (1023 | (512 << 10) | (512 << 20) | (3 << 30)) >>> 0;

/** The parts as a shadow sees them: neighbours in the index buffer become one as long as neither pictures nor movement tell them apart. */
export function casters(prims: readonly Prim[]): Prim[] {
  const out: Prim[] = [];
  for (const p of prims) { if (p.mat.glass) continue; const l = out[out.length - 1]; if (l && !l.mat.cutout && !p.mat.cutout && l.mat.still && p.mat.still && l.base === p.base && l.first + l.count === p.first) l.count += p.count; else out.push({ ...p }); }
  return out;
}

/** Translation of a node in model space (plain LOD meshes have none, wheels and trucks sit at their pivots). */
function pivotOf(nodes: GNode[], i: number): V3 { const p: V3 = [0, 0, 0]; for (let k = i; k >= 0; k = nodes[k].parent) for (let a = 0; a < 3; a++) p[a] += nodes[k].t[a]; return p; }
