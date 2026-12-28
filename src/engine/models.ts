/** Models: every GLB goes into one vertex and one index buffer; materials become bind groups; LODs are index ranges. */
import { type Gpu, type Slot, U, bind, buffer, layout } from './gpu.ts';
import { type Files, type GMaterial, type GNode, type Gltf, parseGltf, toFloat } from './files.ts';
import type { TextureBank, TexKind } from './textures.ts';
import { type V3, octahedral } from './math.ts';
import { MODEL } from './wgsl/gbuffer.ts';
import { createBook } from './gl/pieces.ts';
import type { Place } from './gl/shelf.ts';

export const MATERIAL_SLOTS: Slot[] = ['uniform', 'tex', 'tex', 'tex'];
export interface Material { name: string; group: GPUBindGroup; cutout: boolean; twoSided: boolean; glass: boolean; rock: boolean; foliage: boolean; /** Neither leaves in the wind nor cheering people: its vertices need nothing of the material. */ still: boolean; order: number; /** With WebGL its number in gl/pieces.ts, and the textures that hold its pictures. */ number?: number; tex?: readonly GPUTexture[] }
/** `mesh`, `part`: with WebGL the number of its level of its model, and which part of it this is, see gl/pieces.ts. */
export interface Prim { first: number; count: number; base: number; mat: Material; mesh?: number; part?: number }
/** `casts`: what throws the shadow. Parts that need no picture for that are one draw, whatever they are made of. */
export interface Lod { prims: Prim[]; casts: Prim[]; tris: number }
export interface Model { name: string; file: string; lods: Lod[]; center: V3; radius: number; min: V3; max: V3; pivot: V3; node: number }

/** Where a model file lies in this build: hosted pages carry them as .gltf with their pictures beside them. */
export const modelPath = (files: Pick<Files, 'has'>, file: string): string | undefined => [`models/${file}.glb`, `models/${file}.gltf`].find(p => files.has(p));

export interface Library {
  models: Map<string, Model>;                     // "oak_a", "wagon", "wagon/wheel_fl" ...
  gltf: Map<string, Gltf>;                        // by file name without extension, kept for skins and animations
  /** `fine`: the materials that deserve `maxTexture`, all others and every roughness picture get half of it. */
  /** `cut`: the same as `maxTexture` for pictures with holes. Small ones lose thin stems and blades, and then the tree stands there without its trunk. */
  /** `shrink`: pictures are made small before they reach the graphics chip, for devices with little memory. */
  add(file: string, o?: { maxTexture?: number; keep?: boolean; fine?: RegExp; cut?: number; shrink?: boolean }): Promise<Gltf | null>;
  /** Uploads what has been added since the last call. */
  flush(): void;
  vertices(): GPUBuffer; skins(): GPUBuffer; indices(): GPUBuffer;
  /** Grows whenever these buffers are replaced by larger ones: whoever has recorded draws must record them again. */
  readonly version: number;
  layout: GPUBindGroupLayout;
  /** With WebGL: which corner belongs to what, see gl/pieces.ts. */ readonly pages: GPUBuffer | null;
  /** Set once the ride can begin: from then on what is still to come is unpacked in small pieces and sent to the card one picture at a time. */
  gentle: boolean;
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

export function createLibrary(g: Gpu, files: Files, tex: TextureBank): Library {
  const models = new Map<string, Model>(), gltf = new Map<string, Gltf>(), book = g.gl ? createBook(g, MATERIAL_SLOTS) : null, ml = book?.layout ?? layout(g, 'material', MATERIAL_SLOTS);
  /** One big buffer each for corners, joints and triangles. It keeps some room, so that models which come later are only appended. */
  interface Heap { buf: GPUBuffer | null; used: number; add: Uint8Array[]; room: number; label: string; usage: number }
  const heap = (label: string, usage: number, room: number): Heap => ({ buf: null, used: 0, add: [], room, label, usage: usage | U.copyDst | U.copySrc }), V = heap('vertices', U.vertex, (book ? 19 : 26) << 20), K = heap('skin weights', U.vertex, (book ? 9 : 7) << 20), I = heap('indices', U.index, 10 << 20);              // room for all that comes after the title, so that nothing is made twice
  let nv = 0, ni = 0, nk = 0, dirty = false, version = 0, gentle = false, line: Promise<void> = Promise.resolve(), since = 0;
  const pause = (ms: number) => new Promise<void>(ok => setTimeout(ok, ms)), turn = () => (gentle ? (line = line.then(() => pause(20))) : line);          // one upload every other picture
  const breathe = async () => { if (gentle && performance.now() - since > 4) { await pause(10); since = performance.now(); } }; let spare = 1;
  function settle(h: Heap): void {
    const more = h.add.reduce((n, x) => n + x.length, 0); if (!more) return;
    if (!h.buf || h.used + more > h.buf.size) {
      const old = h.buf, size = Math.ceil((h.used + more + h.room * spare) / 4) * 4; h.buf = g.device.createBuffer({ label: h.label, size, usage: h.usage }); version++;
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
        await turn(); const o = tex[book ? 'shelve' : 'upload'](im, kind, `${file}/${m!.name}/${kind}`, most, kind === 'color-cut' ? farCards(src, m!) : null); im.close(); return o;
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
    get gentle() { return gentle; }, set gentle(on) { gentle = on; }, get spare() { return spare; }, set spare(k) { spare = k; }, models, gltf, layout: ml, pages: book?.pages ?? null, vertices: () => V.buf!, skins: () => K.buf!, indices: () => I.buf!, get version() { return version; },
    async add(file, o = {}) {
      const path = modelPath(files, file); if (!path) return null;
      let src: Gltf; try { src = await parseGltf(files, path); } catch (e) { console.warn(`model ${file} left out: ${(e as Error).message}`); return null; }
      const seen = new Map<string, Promise<GPUTexture | Place>>(), one = (m: GMaterial) => material(m, src, file, o.maxTexture ?? 4096, seen, o.fine, o.shrink, o.cut), mats: Material[] = []; if (o.shrink || gentle) for (const m of src.materials) mats.push(await one(m)); else mats.push(...await Promise.all(src.materials.map(one))); const fallback = src.materials.length ? null : await material(undefined, src, file, 64, seen);
      // nobody sees a model before all of it is there
      const made = new Map<string, Model>(); since = performance.now();
      const level = async (at: number, node: GNode, name: string, lod: number) => {
        const prims: Prim[] = [], min: V3 = [1e9, 1e9, 1e9], max: V3 = [-1e9, -1e9, -1e9]; let tris = 0;
        // solid parts first, glass last, all counted from the same vertex: then neighbours can be drawn together
        const parts = src.meshes[node.mesh].prims.map(p => ({ p, mat: p.material >= 0 ? mats[p.material] : (fallback ?? mats[0]) })), rank = (m: Material) => (m.glass ? 3 : m.order); parts.sort((a, b) => rank(a.mat) - rank(b.mat)); const from = nv, mesh = book?.mesh();
        for (const [part, { p, mat }] of parts.entries()) {
          const P = p.attrs.POSITION.data as Float32Array, count = P.length / 3, N = p.attrs.NORMAL && toFloat(p.attrs.NORMAL), Tn = p.attrs.TANGENT && toFloat(p.attrs.TANGENT), UV = p.attrs.TEXCOORD_0 && toFloat(p.attrs.TEXCOORD_0), C = p.attrs.COLOR_0, CF = C && toFloat(C), J = p.attrs.JOINTS_0?.data, W = p.attrs.WEIGHTS_0 && toFloat(p.attrs.WEIGHTS_0), bones = !!(J && W), wide = book && bones ? BONES : STRIDE, room = book ? book.next(count) : count, buf = new ArrayBuffer(room * wide), d = new DataView(buf);
          for (let i = 0; i < count; i++) {
            if (i % 2048 === 2047) await breathe(); const q = i * wide; for (let a = 0; a < 3; a++) { const x = P[i * 3 + a]; d.setFloat32(q + a * 4, x, true); if (x < min[a]) min[a] = x; if (x > max[a]) max[a] = x; }
            const e = N ? octahedral([N[i * 3], N[i * 3 + 1], N[i * 3 + 2]]) : [0, 1]; d.setInt16(q + 12, Math.round(e[0] * 32767), true); d.setInt16(q + 14, Math.round(e[1] * 32767), true);
            const t = Tn ? [Tn[i * 4], Tn[i * 4 + 1], Tn[i * 4 + 2], Tn[i * 4 + 3]] : [1, 0, 0, 1], u10 = (x: number) => Math.round((Math.min(1, Math.max(-1, x)) * 0.5 + 0.5) * 1023);
            d.setUint32(q + 16, (u10(t[0]) | (u10(t[1]) << 10) | (u10(t[2]) << 20) | ((t[3] < 0 ? 0 : 3) << 30)) >>> 0, true);
            if (UV) { d.setFloat32(q + 20, UV[i * 2], true); d.setFloat32(q + 24, UV[i * 2 + 1], true); }
            for (let a = 0; a < 4; a++) d.setUint8(q + 28 + a, CF ? Math.round((a < C.size ? CF[i * C.size + a] : 1) * 255) : a === 2 || a === 3 ? 255 : 0);
          }
          const sk = new Uint8Array(book ? buf : new ArrayBuffer(count * 8)), step = book ? wide : 8, off = book ? STRIDE : 0;
          if (J && W) for (let i = 0; i < count; i++) {
            const q = off + i * step; let sum = 0; for (let a = 0; a < 4; a++) sum += W[i * 4 + a]; let left = 255, big = 0;
            for (let a = 0; a < 4; a++) { sk[q + a] = J[i * 4 + a]; const w = Math.round(W[i * 4 + a] / (sum || 1) * 255); sk[q + 4 + a] = w; left -= w; if (W[i * 4 + a] > W[i * 4 + big]) big = a; }
            sk[q + 4 + big] += left;
          }
          // WebGL cannot begin to count at another vertex, so there every number counts from the first one of the buffer: of those with bones, or of all the others
          const zero = book ? 0 : from, more = book && bones ? nk : nv - zero, index = more ? Uint32Array.from(p.indices, i => i + more) : p.indices; prims.push({ first: ni, count: p.indices.length, base: zero, mat, mesh, part });
          if (book) { book.mark(more, count, bones, mesh!, mat.number!, part); (bones ? K : V).add.push(new Uint8Array(buf)); if (bones) nk += room; else nv += room; } else { V.add.push(new Uint8Array(buf)); K.add.push(sk); nk += count; nv += count; }
          I.add.push(new Uint8Array(index.buffer, index.byteOffset, index.byteLength)); ni += p.indices.length; tris += p.indices.length / 3; await breathe();
        }
        const casts = casters(prims); prims.sort((a, b) => a.mat.order - b.mat.order);
        let model = made.get(name);
        if (!model) made.set(name, model = { name, file, lods: [], center: [0, 0, 0], radius: 0, min, max, pivot: pivotOf(src.nodes, at), node: at });
        model.lods[lod] = { prims, casts, tris };
        if (lod === 0 || !model.radius) { model.min = min; model.max = max; model.center = [0, 1, 2].map(a => (min[a] + max[a]) / 2) as V3; model.radius = Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) / 2; }
      };
      for (const [at, node] of src.nodes.entries()) if (node.mesh >= 0) { const m = /^(.+?)_LOD(\d)$/.exec(node.name); await level(at, node, m ? m[1] : `${file}/${node.name}`, m ? +m[2] : 0); }
      // a level that is missing is the same as another one; only WebGL has to tell their corners apart
      for (const m of made.values()) for (let l = 0; l < m.lods.length; l++) if (!m.lods[l]) { if (book) await level(m.node, src.nodes[m.node], m.name, l); else m.lods[l] = m.lods.find(Boolean)!; } for (const m of made.values()) models.set(m.name, m);
      dirty = true; if (o.keep) gltf.set(file, src.skins.length || src.animations.length ? src : { ...src, meshes: [], images: [] }); return src;          // of things without bones only the names and places are asked for later
    },
    flush() {
      if (!dirty) return; dirty = false; settle(V); settle(K); settle(I); book?.flush();
    },
  };
}

/** The parts as a shadow sees them: neighbours in the index buffer become one as long as neither pictures nor movement tell them apart. */
export function casters(prims: readonly Prim[]): Prim[] {
  const out: Prim[] = [];
  for (const p of prims) { if (p.mat.glass) continue; const l = out[out.length - 1]; if (l && !l.mat.cutout && !p.mat.cutout && l.mat.still && p.mat.still && l.base === p.base && l.first + l.count === p.first) l.count += p.count; else out.push({ ...p }); }
  return out;
}

/** Translation of a node in model space (plain LOD meshes have none, wheels and trucks sit at their pivots). */
function pivotOf(nodes: GNode[], i: number): V3 { const p: V3 = [0, 0, 0]; for (let k = i; k >= 0; k = nodes[k].parent) for (let a = 0; a < 3; a++) p[a] += nodes[k].t[a]; return p; }
