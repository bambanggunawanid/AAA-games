/** Block compression without compute shaders. The encoders are those of textures.ts; here a pixel of a small picture of whole numbers is one block of four by four, and the picture is
 *  then taken for the texture's bytes without ever leaving the card. A quarter of the memory and of the traffic, which is what phones have least of. */
import { type Gpu, type ScreenPass, T, dataTexture, screenPass } from '../gpu.ts';
import type { Place } from './shelf.ts';
import { BC, MOBILE } from '../textures.ts';
import type { Chores } from '../chores.ts';

/** What most of a piece of a picture has for its opacity, of all that is not clear; 0 if nothing is. */
export function opacity(px: Uint8Array, w: number, x0: number, y0: number, x1: number, y1: number, step = 1): number { const n = new Uint32Array(256); for (let y = y0; y < y1; y += step) for (let x = x0; x < x1; x += step) n[px[(y * w + x) * 4 + 3]]++; let most = 0, top = 0; for (let a = 32; a < 256; a++) if (n[a] > top) { top = n[a]; most = a; } return most; }
const lifters = new WeakMap<Gpu, ScreenPass>();
/** A far tree is a few crossed cards, thinned so that they let through as much sky as its crown does. The full way makes a dither of that, but the light one cuts at 0.45: a tree
 *  that is thinner than that would vanish between eighty and three hundred metres, where its picture is not yet made smaller. It gets twice the opacity. `at`: its place in the texture.
 *  Only cypress_b stays thin: its far cards lie below a third, and there the file has lost their colours (art/blender/trees.py takes them for background and paints over them). */
export function lift(g: Gpu, t: GPUTexture, at: readonly number[]): void { const p = piece(t, at); raise(g, t, p, g.gl!.read(t, ...p)); }
/** The same without waiting for the card, which would hold up the picture that it is drawing. */
export async function liftLater(g: Gpu, t: GPUTexture, at: readonly number[]): Promise<void> { const p = piece(t, at); raise(g, t, p, await g.gl!.readLater(t, ...p)); }
const piece = (t: GPUTexture, at: readonly number[]): [number, number, number, number] => { const x = Math.floor(at[0] * t.width), y = Math.floor(at[1] * t.height); return [x, y, Math.ceil(at[2] * t.width) - x, Math.ceil(at[3] * t.height) - y]; };
function raise(g: Gpu, t: GPUTexture, [x0, y0, w, h]: [number, number, number, number], px: Uint8Array): void {
  const most = opacity(px, w, 0, 0, w, h, w * h > 65536 ? 3 : 1); if (most < 84 || most >= 117) return;
  let pass = lifters.get(g); if (!pass) lifters.set(g, pass = screenPass(g, 'lift', '@fragment fn fs(i: FS) -> @location(0) vec4f { return vec4f(0.0, 0.0, 0.0, 1.0); }', [{ format: t.format, writeMask: 8, blend: { color: { srcFactor: 'zero', dstFactor: 'one' }, alpha: { srcFactor: 'dst-alpha', dstFactor: 'one' } } }], []));
  const e = g.device.createCommandEncoder(), p = e.beginRenderPass({ colorAttachments: [{ view: t.createView({ baseMipLevel: 0, mipLevelCount: 1 }), loadOp: 'load', storeOp: 'store' }] }); p.setViewport(x0, y0, w, h, 0, 1); pass.draw(p); p.end(); g.queue.submit([e.finish()]);
}

/** `srgb`: such pictures cannot be seen as plain numbers here, so what the card has made linear goes back. */
export function packCode(code: string, srgb: boolean): string {
  const c = code.replace(/@group\(0\) @binding\(1\) var<storage[^\n]*\n@group\(0\) @binding\(2\)[^\n]*\n/, '').replace(/struct P \{[^\n]*\n/, '').replaceAll('vec2u(p.w, p.h) - 1u', 'textureDimensions(src) - 1u')
    .replace(/@compute @workgroup_size\(8, 8\) fn (\w+)\(@builtin\(global_invocation_id\) id: vec3u\) \{\n[^\n]*?return; \}\n?/g, '@fragment fn $1(@builtin(position) at: vec4f) -> @location(0) vec4u { let id = vec2u(at.xy);\n')
    .replaceAll('for (var i = 0u; i < 4u; i++) { dst[o + i] = bits[i]; }', 'return vec4u(bits[0], bits[1], bits[2], bits[3]);').replace(/dst\[o\] = r\.x; dst\[o \+ 1u\] = r\.y; dst\[o \+ 2u\] = g\.x; dst\[o \+ 3u\] = g\.y;/g, 'return vec4u(r, g);').replace(/let o = p\.at \+ id\.y \* p\.stride \+ id\.x \* 4u; ?/g, '')
    .replace('reverseBits(k) >> (32u - n)', 'select(((k & 1u) << 1u) | (k >> 1u), ((k & 1u) << 2u) | (k & 2u) | (k >> 2u), n == 3u)')
    // GLSL ES 3.00 has no tables of tables
    .replace(/const T = array<array<f32, 8>, 6>\(([\s\S]*?)\);\n/, (_, t: string) => `const T = array<f32, 48>(${t.replace(/array<f32, 8>\(([^)]*)\)/g, '$1')});\n`).replace('var t = T[k];', 'let t0 = k * 8u;').replace(/\bt\[(\w)\]/g, (_, i: string) => `T[t0 + ${i}${/\d/.test(i) ? 'u' : ''}]`)
    .replace('px[i] = textureLoad(src, vec2i(c), 0) * 255.0;', srgb ? 'let t = textureLoad(src, vec2i(c), 0); px[i] = vec4f(round(select(1.055 * pow(t.rgb, vec3f(1.0 / 2.4)) - 0.055, t.rgb * 12.92, t.rgb <= vec3f(0.0031308)) * 255.0), t.a * 255.0);' : 'px[i] = textureLoad(src, vec2i(c), 0) * 255.0;');
  if (/@compute|dst\[|\bp\.\w/.test(c)) throw new Error('the encoders have changed, see gl/pack.ts'); return c;
}

/** `layers`: also into the layers of a texture that holds several pictures. */
interface Way { format: GPUTextureFormat; pass: ScreenPass; layers: boolean }
interface Packer {
  (src: GPUTexture, normals: boolean, srgb: boolean, label: string): GPUTexture | null; /** Whether colours can be packed at all. */ able(): boolean;
  /** The same into a layer that `find` gives for this format. */ onto(src: GPUTexture, normals: boolean, srgb: boolean, label: string, find: (f: GPUTextureFormat) => Place): Place | null;
  /** The same, one level in a picture. */ slowly(src: GPUTexture, normals: boolean, srgb: boolean, chores: Chores, find: (f: GPUTextureFormat) => Place): Promise<Place | null>;
}
const packers = new WeakMap<Gpu, Packer>();
/** Makes a compressed copy of a texture with all its levels; null where this device cannot. */
export function packerOf(g: Gpu): Packer { let p = packers.get(g); if (!p) packers.set(g, p = createPacker(g)); return p; }
function createPacker(g: Gpu): Packer {
  const { gl } = g, D = g.device, ways = new Map<string, Way | null>(); let sheet: GPUTexture | null = null;
  const alone = (way: Way, src: GPUTexture, label: string) => run(way, src, D.createTexture({ label, size: [src.width, src.height], format: way.format, usage: T.sampled | T.copyDst, mipLevelCount: src.mipLevelCount }));
  const run = (way: Way, src: GPUTexture, t: GPUTexture, layer = 0): GPUTexture => { for (const _ of levels(way, src, t, layer)) { /* all at once */ } return t; };
  /** Stops after every level that is worth it; others may pack something meanwhile. */
  function* levels(way: Way, src: GPUTexture, t: GPUTexture, layer: number): Generator<void, void> {
    const w = src.width, h = src.height;
    const W = Math.ceil(w / 4), H = Math.ceil(h / 4), room = () => { if (!sheet || sheet.width < W || sheet.height < H) { const old = sheet; sheet = D.createTexture({ label: 'blocks', size: [Math.max(W, old?.width ?? 128), Math.max(H, old?.height ?? 128)], format: 'rgba32uint', usage: T.target }); old?.destroy(); } return sheet; };
    for (let i = 0; i < src.mipLevelCount; i++) {
      if (i && i < 4) yield; const sheet = room(), e = D.createCommandEncoder(), p = e.beginRenderPass({ colorAttachments: [{ view: sheet.createView(), loadOp: 'load', storeOp: 'store' }] }); p.setViewport(0, 0, Math.max(1, (w >> i) + 3 >> 2), Math.max(1, (h >> i) + 3 >> 2), 0, 1); way.pass.draw(p, way.pass.bind([src.createView({ baseMipLevel: i, mipLevelCount: 1 })])); p.end(); gl!.blocks(sheet, t, i, layer); g.queue.submit([e.finish()]);
    } if (sheet && sheet.width * sheet.height > 65536) { sheet.destroy(); sheet = null; }                                  // only the maps of the land need a large one
  }
  /** What a shader sees of a texture, as bytes. */
  function look(t: GPUTexture, srgb: boolean): Uint8Array {
    const as: GPUTextureFormat = srgb ? 'rgba8unorm-srgb' : 'rgba8unorm', out = D.createTexture({ label: 'look', size: [t.width, t.height], format: as, usage: T.target }), many = t.depthOrArrayLayers > 1, pass = screenPass(g, 'look', `@group(0) @binding(0) var src: texture_2d${many ? '_array' : ''}<f32>;\n@fragment fn fs(i: FS) -> @location(0) vec4f { return textureLoad(src, vec2i(i.pos.xy), ${many ? '1, ' : ''}0); }`, [as], [many ? 'array' : 'tex-uf']);
    const p = D.createCommandEncoder().beginRenderPass({ colorAttachments: [{ view: out.createView(), loadOp: 'clear', storeOp: 'store' }] }); pass.draw(p, pass.bind([t])); p.end(); const px = gl!.read(out); out.destroy(); return px;
  }
  /** Finds out what there is, and trusts it only after a small picture has come through it unharmed. */
  function find(normals: boolean, srgb: boolean): Way | null {
    for (const [format, code, entry] of (normals ? [['eac-rg11unorm', MOBILE, 'eac'], ['bc5-rg-unorm', BC, 'bc5']] : [[`astc-4x4-unorm${srgb ? '-srgb' : ''}`, MOBILE, 'astc'], [`bc7-rgba-unorm${srgb ? '-srgb' : ''}`, BC, 'bc7']]) as [GPUTextureFormat, string, string][]) {
      if (!gl!.knows(format)) continue; const way: Way = { format, layers: false, pass: screenPass(g, `pack ${entry}`, packCode(code, srgb), ['rgba32uint'], ['tex-uf'], [], { entry }) }, N = 16, px = new Uint8Array(N * N * 4); for (let i = 0; i < N * N; i++) { const t = i % N + (i >> 4); px.set([40 + t * 6, 230 - t * 5, normals ? 0 : 90 + t * 3, normals || i < N * 8 ? 255 : 120], i * 4); }
      const src = dataTexture(g, 'trial', N, N, srgb ? 'rgba8unorm-srgb' : 'rgba8unorm', px, 4), off = (t: GPUTexture) => { const back = look(t, srgb); let worst = 0; for (let i = 0; i < N * N * 4; i++) if (!normals || i % 4 < 2) worst = Math.max(worst, Math.abs(back[i] - px[i])); t.destroy(); return worst; }, worst = off(alone(way, src, 'trial'));
      if (worst <= 10) { const two = off(run(way, src, D.createTexture({ label: 'trial of layers', size: [N, N, 2], format, usage: T.sampled | T.copyDst }), 1)); way.layers = two <= 10; if (!way.layers) console.warn(`${format} is off by ${two} in the layers of a texture here, pictures of models stay as they are`); src.destroy(); return way; }
      src.destroy(); console.warn(`${format} is off by ${worst} here, textures stay as they are`);
    } return null;
  }
  const wayOf = (normals: boolean, srgb: boolean) => { const key = `${normals} ${srgb}`; let way = ways.get(key); if (way === undefined) { try { way = find(normals, srgb); } catch (e) { console.warn('no compression:', String(e)); way = null; } ways.set(key, way); } return way; };
  return Object.assign((src: GPUTexture, normals: boolean, srgb: boolean, label: string) => { const way = wayOf(normals, srgb); return way && alone(way, src, label); }, {
    able: () => !!wayOf(false, true)?.layers, onto(src: GPUTexture, normals: boolean, srgb: boolean, label: string, find: (f: GPUTextureFormat) => Place) { const way = wayOf(normals, srgb); if (!way?.layers) return null; const at = find(way.format); run(way, src, at.tex, at.layer); return at; },
    async slowly(src: GPUTexture, normals: boolean, srgb: boolean, chores: Chores, find: (f: GPUTextureFormat) => Place) { const way = wayOf(normals, srgb); if (!way?.layers) return null; const at = find(way.format), it = levels(way, src, at.tex, at.layer); do await chores.whole(); while (!it.next().done); return at; },
  });
}
