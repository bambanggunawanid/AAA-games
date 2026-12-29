/** Models: every GLB goes into one vertex and one index buffer; materials become bind groups; LODs are index ranges. */
import { type Gpu, type Slot, U, bind, buffer, layout } from './gpu.ts';
import { type Files, type GMaterial, type GNode, type Gltf, decodePng, parseGltf, toFloat } from './files.ts';
import { type Coarse, type Light, lightened, readCoarse } from './coarse.ts';
import type { TextureBank, TexKind } from './textures.ts';
import { type V3, octahedral } from './math.ts';
import { MODEL } from './wgsl/gbuffer.ts';

export const MATERIAL_SLOTS: Slot[] = ['uniform', 'tex', 'tex', 'tex'];
export interface Material { name: string; group: GPUBindGroup; cutout: boolean; twoSided: boolean; glass: boolean; rock: boolean; foliage: boolean; /** Neither leaves in the wind nor cheering people: its vertices need nothing of the material. */ still: boolean; order: number }
/** `skin`: where joints and weights of the first vertex of the buffer would lie, in bytes; may be before its beginning. */
export interface Prim { first: number; count: number; base: number; mat: Material; skin?: number }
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
  /** Uploads what has been added since the last call. */
  flush(): void;
  vertices(): GPUBuffer; skins(): GPUBuffer; indices(): GPUBuffer;
  /** Grows whenever these buffers are replaced by larger ones: whoever has recorded draws must record them again. */
  readonly version: number;
  layout: GPUBindGroupLayout;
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

/** Where in its picture a plant keeps the cards that stand for it far away: left, top, right, bottom, from 0 to 1. */
export function farCards(src: Pick<Gltf, 'nodes' | 'meshes' | 'materials'>, m: GMaterial): [number, number, number, number] | null {
  const at: [number, number, number, number] = [1, 1, 0, 0], own = src.materials.indexOf(m); for (const n of src.nodes) if (n.mesh >= 0 && /_LOD3$/.test(n.name)) for (const p of src.meshes[n.mesh].prims) { const uv = p.attrs.TEXCOORD_0 && toFloat(p.attrs.TEXCOORD_0); if (!uv || p.material !== own) continue; for (let i = 0; i < uv.length; i++) { const k = i & 1; at[k] = Math.min(at[k], uv[i]); at[k + 2] = Math.max(at[k + 2], uv[i]); } }
  return at[2] > at[0] && at[0] >= 0 && at[1] >= 0 && at[2] <= 1 && at[3] <= 1 ? at : null;
}

export function createLibrary(g: Gpu, files: Files, tex: TextureBank): Library {
  const models = new Map<string, Model>(), gltf = new Map<string, Gltf>(), ml = layout(g, 'material', MATERIAL_SLOTS); let lighter: Promise<Coarse | null> = Promise.resolve(null);
  /** One big buffer each for corners, joints and triangles. It keeps some room, so that models which come later are only appended. */
  interface Heap { buf: GPUBuffer | null; used: number; add: Uint8Array[]; room: number; label: string; usage: number }
  const heap = (label: string, usage: number, room: number): Heap => ({ buf: null, used: 0, add: [], room, label, usage: usage | U.copyDst | U.copySrc }), V = heap('vertices', U.vertex, 26 << 20), K = heap('skin weights', U.vertex, g.gl ? 2 << 20 : 7 << 20), I = heap('indices', U.index, 10 << 20);              // room for all that comes after the title, so that nothing is made twice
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

  async function material(m: GMaterial | undefined, src: Gltf, file: string, max: number, shared: Map<string, Promise<GPUTexture>>, fine?: RegExp, shrink = false, cut?: number): Promise<Material> {
    const load = (i: number, kind: TexKind, none: GPUTexture) => {                       // materials of one file may share an image
      if (i < 0) return none; const key = `${i} ${kind}`; let t = shared.get(key);
      const most = cut && kind === 'color-cut' ? cut : fine && (kind === 'data' || !fine.test(m!.name)) ? max / 2 : max;
      if (!t) shared.set(key, t = src.images[i]().then(async im => {
        const k = most / Math.max(im.width, im.height); if (shrink && k < 1) { const big = im; im = await createImageBitmap(big, { resizeWidth: Math.max(4, Math.round(big.width * k)), resizeHeight: Math.max(4, Math.round(big.height * k)), resizeQuality: 'medium', premultiplyAlpha: 'none', colorSpaceConversion: 'none' }); big.close(); }
        await turn(); const o = tex.upload(im, kind, `${file}/${m!.name}/${kind}`, most, kind === 'color-cut' ? farCards(src, m!) : null); im.close(); return o;
      })); return t;
    };
    const mm: GMaterial = m ?? { name: 'default', shader: 'standard', tint: false, color: [0.6, 0.6, 0.6, 1], rough: 0.8, metal: 0, emissive: [0, 0, 0], cutout: false, twoSided: false, normalScale: 1, base: -1, normal: -1, orm: -1, emit: -1, extras: {} };
    const white = tex.solid(255, 255, 255), flat = tex.solid(128, 128, 255), s = mm.shader;
    const [a, n, o] = await Promise.all([load(mm.base, mm.cutout ? 'color-cut' : 'color', white), load(mm.normal, 'normal', flat), load(mm.orm, 'data', white)]);
    const id = s === 'foliage' ? MODEL.foliage : s === 'cloth' || s === 'crowd' ? MODEL.cloth : s === 'skin' ? MODEL.skin : s === 'paint' ? MODEL.paint : MODEL.standard, foliage = s === 'foliage';
    const u = buffer(g, `mat ${mm.name}`, new Float32Array([...mm.color.slice(0, 4), mm.rough, foliage ? 1 : mm.metal, mm.normalScale, id, ...(s === 'glow' ? [Number(mm.extras.dk_glow ?? 5), mm.extras.dk_night ? 1 : 0, 0] : [(mm.emissive[0] * 0.2126 + mm.emissive[1] * 0.7152 + mm.emissive[2] * 0.0722) / 0.7, 0, mm.extras.dk_ao || mm.name === 'bark' ? 1 : 0]),          // the last: vertex colour B holds the shade of corners and crowns
      mm.tint ? 1 : 0, mm.cutout ? 0.5 : 0, s === 'rock' ? 1 : 0, mm.normal < 0 ? 1 : 0, s === 'crowd' ? -1 : Number(mm.extras.dk_flutter ?? (s === 'cloth' ? 1 : 0))]), U.uniform);
    return { name: mm.name, group: bind(g, ml, [u, a, n, o], `${file}/${mm.name}`), cutout: mm.cutout, twoSided: mm.twoSided || foliage, glass: s === 'glass', rock: s === 'rock', foliage, still: !foliage && s !== 'crowd', order: mm.cutout ? 2 : 1 };
  }

  return {
    get gentle() { return gentle; }, set gentle(on) { gentle = on; }, get spare() { return spare; }, set spare(k) { spare = k; }, models, gltf, layout: ml, coarse(path) { if (files.has(path)) lighter = files.bytes(path).then(decodePng).then(readCoarse).catch(e => { console.warn(`no coarser levels: ${(e as Error).message}`); return null; }); }, vertices: () => V.buf!, skins: () => K.buf!, indices: () => I.buf!, get version() { return version; },
    async add(file, o = {}) {
      const path = modelPath(files, file); if (!path) return null;
      let src: Gltf; try { src = await parseGltf(files, path); } catch (e) { console.warn(`model ${file} left out: ${(e as Error).message}`); return null; }
      const seen = new Map<string, Promise<GPUTexture>>(), one = (m: GMaterial) => material(m, src, file, o.maxTexture ?? 4096, seen, o.fine, o.shrink, o.cut), mats: Material[] = []; if (o.shrink || gentle) for (const m of src.materials) mats.push(await one(m)); else mats.push(...await Promise.all(src.materials.map(one))); const fallback = src.materials.length ? null : await material(undefined, src, file, 64, seen);
      // nobody sees a model before all of it is there
      const made = new Map<string, Model>(); since = performance.now(); const baked = o.shrink ? await lighter : null, share = baked?.files[file], throws = new Map<string, Prim[]>(), shade = mats.find(m => !m.cutout && !m.glass && m.still) ?? mats[0];
      let own = src; if (share) try { own = lightened(src, share, baked!.steps); } catch (e) { console.warn(`${file} as it is: ${(e as Error).message}`); }
      for (const [at, node] of own.nodes.entries()) {
        if (node.mesh < 0) continue;
        const m = /^(.+?)_LOD(\d)$/.exec(node.name), body = own !== src && node.name.endsWith('_CAST'), name = m ? m[1] : body ? node.name.slice(0, -5) : `${file}/${node.name}`, lod = m ? +m[2] : 0, prims: Prim[] = [], min: V3 = [1e9, 1e9, 1e9], max: V3 = [-1e9, -1e9, -1e9]; let tris = 0;
        // solid parts first, glass last, all counted from the same vertex: then neighbours can be drawn together
        const parts = own.meshes[node.mesh].prims.map(p => ({ p, mat: body ? shade : p.material >= 0 ? mats[p.material] : (fallback ?? mats[0]) })), rank = (m: Material) => (m.glass ? 3 : m.order); parts.sort((a, b) => rank(a.mat) - rank(b.mat)); const from = nv;
        for (const { p, mat } of parts) {
          const P = p.attrs.POSITION.data as Float32Array, count = P.length / 3, N = p.attrs.NORMAL && toFloat(p.attrs.NORMAL), Tn = p.attrs.TANGENT && toFloat(p.attrs.TANGENT), UV = p.attrs.TEXCOORD_0 && toFloat(p.attrs.TEXCOORD_0), C = p.attrs.COLOR_0, CF = C && toFloat(C), buf = new ArrayBuffer(count * STRIDE), d = new DataView(buf);
          for (let i = 0; i < count; i++) {
            if (i % 2048 === 2047) await breathe(); const q = i * STRIDE; for (let a = 0; a < 3; a++) { const x = P[i * 3 + a]; d.setFloat32(q + a * 4, x, true); if (x < min[a]) min[a] = x; if (x > max[a]) max[a] = x; }
            const e = N ? octahedral([N[i * 3], N[i * 3 + 1], N[i * 3 + 2]]) : [0, 1]; d.setInt16(q + 12, Math.round(e[0] * 32767), true); d.setInt16(q + 14, Math.round(e[1] * 32767), true);
            const t = Tn ? [Tn[i * 4], Tn[i * 4 + 1], Tn[i * 4 + 2], Tn[i * 4 + 3]] : [1, 0, 0, 1], u10 = (x: number) => Math.round((Math.min(1, Math.max(-1, x)) * 0.5 + 0.5) * 1023);
            d.setUint32(q + 16, (u10(t[0]) | (u10(t[1]) << 10) | (u10(t[2]) << 20) | ((t[3] < 0 ? 0 : 3) << 30)) >>> 0, true);
            if (UV) { d.setFloat32(q + 20, UV[i * 2], true); d.setFloat32(q + 24, UV[i * 2 + 1], true); }
            for (let a = 0; a < 4; a++) d.setUint8(q + 28 + a, CF ? Math.round((a < C.size ? CF[i * C.size + a] : 1) * 255) : a === 2 || a === 3 ? 255 : 0);
          }
          const sk = new Uint8Array(count * 8), J = p.attrs.JOINTS_0?.data, W = p.attrs.WEIGHTS_0 && toFloat(p.attrs.WEIGHTS_0);
          if (J && W) for (let i = 0; i < count; i++) {
            let sum = 0; for (let a = 0; a < 4; a++) sum += W[i * 4 + a]; let left = 255, big = 0;
            for (let a = 0; a < 4; a++) { sk[i * 8 + a] = J[i * 4 + a]; const w = Math.round(W[i * 4 + a] / (sum || 1) * 255); sk[i * 8 + 4 + a] = w; left -= w; if (W[i * 4 + a] > W[i * 4 + big]) big = a; }
            sk[i * 8 + 4 + big] += left;
          }
          // WebGL cannot begin to count at another vertex, so there every number counts from the first one of the buffer. But bones are only kept for whoever has some, and then it has to
          const bones = !!(J && W), zero = g.gl && !bones ? 0 : from; prims.push({ first: ni, count: p.indices.length, base: zero, mat, skin: g.gl && bones ? (nk - nv) * 8 : 0 }); const off = nv - zero, index = off ? Uint32Array.from(p.indices, i => i + off) : p.indices;
          V.add.push(new Uint8Array(buf)); if (!g.gl || bones) { K.add.push(sk); nk += count; } I.add.push(new Uint8Array(index.buffer, index.byteOffset, index.byteLength)); nv += count; ni += p.indices.length; tris += p.indices.length / 3; await breathe();
        }
        const casts = casters(prims); prims.sort((a, b) => a.mat.order - b.mat.order); if (body) { throws.set(name, casts); continue; }
        let model = made.get(name);
        if (!model) made.set(name, model = { name, file, lods: [], center: [0, 0, 0], radius: 0, min, max, pivot: pivotOf(own.nodes, at), node: at });
        model.lods[lod] = { prims, casts, tris };
        if (lod === 0 || !model.radius) { model.min = min; model.max = max; model.center = [0, 1, 2].map(a => (min[a] + max[a]) / 2) as V3; model.radius = Math.hypot(max[0] - min[0], max[1] - min[1], max[2] - min[2]) / 2; }
      }
      for (const m of made.values()) models.set(m.name, m); for (const m of made.values()) for (let l = 0; l < m.lods.length; l++) m.lods[l] ??= m.lods.find(Boolean)!; if (own !== src) lighten(made, share!.models, throws, src);
      dirty = true; if (o.keep) gltf.set(file, src.skins.length || src.animations.length ? src : { ...src, meshes: [], images: [] }); return src;          // of things without bones only the names and places are asked for later
    },
    flush() {
      if (!dirty) return; dirty = false; settle(V); settle(K); settle(I);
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

/** The parts as a shadow sees them: neighbours in the index buffer become one as long as neither pictures nor movement tell them apart. */
export function casters(prims: readonly Prim[]): Prim[] {
  const out: Prim[] = [];
  for (const p of prims) { if (p.mat.glass) continue; const l = out[out.length - 1]; if (l && !l.mat.cutout && !p.mat.cutout && l.mat.still && p.mat.still && l.base === p.base && l.first + l.count === p.first) l.count += p.count; else out.push({ ...p }); }
  return out;
}

/** Translation of a node in model space (plain LOD meshes have none, wheels and trucks sit at their pivots). */
function pivotOf(nodes: GNode[], i: number): V3 { const p: V3 = [0, 0, 0]; for (let k = i; k >= 0; k = nodes[k].parent) for (let a = 0; a < 3; a++) p[a] += nodes[k].t[a]; return p; }
