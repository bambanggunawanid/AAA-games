/** What the picture may cost. `auto` starts from a guess and then lets the frame time decide the render scale. */
import type { QualityName } from '../ui/types.ts';

export interface Quality {
  name: string; scale: number; minScale: number; shadow: number; splits: [number, number, number, number]; soft: boolean; contact: boolean;
  aoSlices: number; aoSteps: number; volumeSteps: number; volumeDiv: number; blurSamples: number;
  grass: number; grassFar: number; lod: number; aniso: number; maxTexture: number; terrain: number; /** Fineness of the sea in the full way. */ sea: number;
  /** The most pixels that are drawn. In the full way that is also the size of the canvas. */ maxPixels: number;
  /** The light way of drawing (lite.ts), for tablets and weak chips; fixed while the page is open. */
  lite: boolean;
  /** All of the land and everybody who can be met is fetched. Without it only what the title shows, and the riders one needs: for a device that has run out of memory. */
  whole: boolean;
  /** Share of the small things of the land that is drawn; blur of the picture's edges at speed in the light way. */
  density: number; rush: number;
  /** What High and Ultra add (docs/RICHER.md); 0 = off. Slices of light that bounces between things in the picture; steps of a search for reflections in it;
   *  lamps that throw shadows at night; motes, leaves, spray and fireflies around the camera; steps of depth in gravel, soil and rock close by. */
  bounce: number; mirror: number; lampShadows: number; air: number; relief: number;
}
const LOW: Quality = { name: 'low', lite: true, whole: true, bounce: 0, mirror: 0, lampShadows: 0, air: 0, relief: 0, density: 0.6, rush: 1, scale: 1, minScale: 0.5, shadow: 1024, splits: [8, 34, 34, 34], soft: false, contact: false, aoSlices: 1, aoSteps: 3, volumeSteps: 8, volumeDiv: 6, blurSamples: 6, grass: 0.4, grassFar: 60, lod: 0.45, aniso: 4, maxTexture: 1024, terrain: 1.35, sea: 1, maxPixels: 1.3e6 };
const P: Record<Exclude<QualityName, 'auto'>, Quality> = {
  // a quarter of the pictures' memory and a third of the corners
  least: { ...LOW, name: 'least', whole: false, maxTexture: 512 },
  low: LOW,
  medium: { name: 'medium', lite: false, whole: true, bounce: 0, mirror: 0, lampShadows: 0, air: 160, relief: 0, density: 1, rush: 0, scale: 0.75, minScale: 0.5, shadow: 1536, splits: [7, 24, 75, 190], soft: true, contact: true, aoSlices: 1, aoSteps: 5, volumeSteps: 12, volumeDiv: 4, blurSamples: 8, grass: 0.7, grassFar: 130, lod: 0.8, aniso: 8, maxTexture: 2048, terrain: 1.9, sea: 1, maxPixels: 2.2e6 },
  high: { name: 'high', lite: false, whole: true, bounce: 1, mirror: 12, lampShadows: 1, air: 500, relief: 0, density: 1, rush: 0, scale: 1, minScale: 0.5, shadow: 2048, splits: [6.5, 22, 75, 240], soft: true, contact: true, aoSlices: 2, aoSteps: 5, volumeSteps: 20, volumeDiv: 3, blurSamples: 10, grass: 1.25, grassFar: 230, lod: 1.15, aniso: 12, maxTexture: 2048, terrain: 2.3, sea: 1.15, maxPixels: 3.8e6 },
  ultra: { name: 'ultra', lite: false, whole: true, bounce: 2, mirror: 28, lampShadows: 4, air: 1600, relief: 12, density: 1, rush: 0, scale: 1, minScale: 0.58, shadow: 4096, splits: [6.5, 22, 80, 300], soft: true, contact: true, aoSlices: 3, aoSteps: 8, volumeSteps: 32, volumeDiv: 2, blurSamples: 16, grass: 2, grassFar: 340, lod: 2, aniso: 16, maxTexture: 4096, terrain: 3, sea: 1.6, maxPixels: 8.5e6 },
};
/** The light way moves between these by itself, from old tablets to new ones (rhythm.ts). */
export const STEPS: readonly Pick<Quality, 'lod' | 'grass' | 'grassFar' | 'density' | 'maxPixels' | 'rush'>[] = [
  { lod: 0.28, grass: 0.22, grassFar: 36, density: 0.35, maxPixels: 0.85e6, rush: 0 },
  { lod: 0.42, grass: 0.36, grassFar: 55, density: 0.6, maxPixels: 1.15e6, rush: 1 },
  { lod: 0.56, grass: 0.55, grassFar: 80, density: 0.85, maxPixels: 1.6e6, rush: 1 },
  { lod: 0.78, grass: 0.8, grassFar: 115, density: 1, maxPixels: 2.3e6, rush: 1 },
];
/** The canvas of the light way: as fine as the screen, so that the browser has nothing to smear, but the last pass works on every pixel of it, and on a common phone two of them cost as much as one that is drawn. So there are at
 *  most `per` for each drawn one, `rows` lines and `most` in all. */
export const CANVAS = { per: 2.1, rows: 1080, most: 2.7e6 };
/** Millions of drawn pixels: the fewest there may be, and those that are worth looking at. A small screen needs less. */
export const LEAST = (screen: number): number => Math.min(0.3, 0.3 * screen), GOOD = (screen: number): number => Math.min(0.55, 0.55 * screen);
export function qualityFor(name: QualityName, adapter: string, mobile: boolean): Quality {
  if (name !== 'auto') return { ...P[name] };
  if (mobile) return { ...P.low };
  return { ...(/intel|integrated|uhd|iris|swiftshader/i.test(adapter) ? P.medium : P.high) };
}
