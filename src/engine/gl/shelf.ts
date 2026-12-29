/** Pictures of the same size and format lie in the layers of one texture. Then things that differ only in their pictures can be drawn with one call (gl/pieces.ts): which picture belongs to a corner is a number, and
 *  nothing has to be bound anew between two of them. Without that every material costs a phone three textures and seven calls, sixty times in a picture. */
import { type Gpu, T } from '../gpu.ts';
import { packerOf } from './pack.ts';
import type { Chores } from '../chores.ts';

export interface Place { tex: GPUTexture; layer: number }
/** How many layers a texture gets when a new one is needed. More of them mean fewer calls, but those that stay empty cost memory all the same: so large pictures get few, and small ones too, because there are not many of them;
 *  and where nothing can be packed, on old phones with little memory, a texture is only half as large. */
export const layersFor = (bytes: number, packed: boolean): number => Math.min(bytes < 3e5 ? 8 : 16, Math.max(2, Math.round((packed ? 5.6e6 : 2.8e6) / bytes)));

export interface Shelves {
  /** Takes a picture with all its levels off the hands of the caller: packed where this device can, else as it is. */
  put(src: GPUTexture, normals: boolean, srgb: boolean, label: string): Place;
  /** The same while the game runs, one level in a picture. */ putSlowly(src: GPUTexture, normals: boolean, srgb: boolean, chores: Chores): Promise<Place>;
  /** Textures in use, for tests. */ readonly all: readonly GPUTexture[];
}
const shelves = new WeakMap<Gpu, Shelves>();
export function shelvesOf(g: Gpu): Shelves { let s = shelves.get(g); if (!s) shelves.set(g, s = createShelves(g)); return s; }
function createShelves(g: Gpu): Shelves {
  const open = new Map<string, { tex: GPUTexture; used: number }>(), all: GPUTexture[] = [], D = g.device;
  const free = (w: number, h: number, mips: number, format: GPUTextureFormat): Place => {
    const key = `${w} ${h} ${mips} ${format}`; let s = open.get(key); if (!s || s.used >= s.tex.depthOrArrayLayers) { const each = g.gl!.each(format), n = layersFor(w * h * each * 1.33, each === 1); open.set(key, s = { tex: D.createTexture({ label: `shelf ${w}x${h} ${format}`, size: [w, h, n], format, usage: T.sampled | T.copyDst, mipLevelCount: mips }), used: 0 }); all.push(s.tex); }
    return { tex: s.tex, layer: s.used++ };
  };
  const packs = (src: GPUTexture) => !(src.width % 4 || src.height % 4), room = (src: GPUTexture) => (format: GPUTextureFormat) => free(src.width, src.height, src.mipLevelCount, format);
  const asItIs = (src: GPUTexture): Place => { const { width: w, height: h, mipLevelCount: mips } = src, at = room(src)(src.format), e = D.createCommandEncoder(); for (let m = 0; m < mips; m++) e.copyTextureToTexture({ texture: src, mipLevel: m }, { texture: at.tex, mipLevel: m, origin: [0, 0, at.layer] }, [Math.max(1, w >> m), Math.max(1, h >> m)]); g.queue.submit([e.finish()]); return at; };
  return {
    all,
    put(src, normals, srgb, label) { const at = (packs(src) ? packerOf(g).onto(src, normals, srgb, label, room(src)) : null) ?? asItIs(src); src.destroy(); return at; },
    async putSlowly(src, normals, srgb, chores) { const at = (packs(src) ? await packerOf(g).slowly(src, normals, srgb, chores, room(src)) : null) ?? asItIs(src); src.destroy(); return at; },
  };
}
