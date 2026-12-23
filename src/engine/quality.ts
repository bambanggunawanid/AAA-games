/** What the picture may cost. `auto` starts from a guess and then lets the frame time decide the render scale. */
import type { QualityName } from '../ui/types.ts';

export interface Quality {
  name: string; scale: number; minScale: number; shadow: number; splits: [number, number, number, number]; soft: boolean; contact: boolean;
  aoSlices: number; aoSteps: number; volumeSteps: number; volumeDiv: number; blurSamples: number;
  grass: number; grassFar: number; lod: number; aniso: number; maxTexture: number; terrain: number; maxPixels: number;
}
const P: Record<'low' | 'medium' | 'high' | 'ultra', Quality> = {
  low: { name: 'low', scale: 0.62, minScale: 0.45, shadow: 1024, splits: [7, 24, 70, 150], soft: false, contact: false, aoSlices: 1, aoSteps: 3, volumeSteps: 8, volumeDiv: 6, blurSamples: 6, grass: 0.4, grassFar: 75, lod: 0.55, aniso: 4, maxTexture: 1024, terrain: 1.5, maxPixels: 1.5e6 },
  medium: { name: 'medium', scale: 0.75, minScale: 0.5, shadow: 1536, splits: [7, 24, 75, 190], soft: true, contact: true, aoSlices: 1, aoSteps: 5, volumeSteps: 12, volumeDiv: 4, blurSamples: 8, grass: 0.7, grassFar: 130, lod: 0.8, aniso: 8, maxTexture: 2048, terrain: 1.9, maxPixels: 2.2e6 },
  high: { name: 'high', scale: 1, minScale: 0.6, shadow: 2048, splits: [6.5, 22, 75, 240], soft: true, contact: true, aoSlices: 2, aoSteps: 5, volumeSteps: 16, volumeDiv: 3, blurSamples: 10, grass: 1, grassFar: 200, lod: 1, aniso: 8, maxTexture: 2048, terrain: 2.1, maxPixels: 3.8e6 },
  ultra: { name: 'ultra', scale: 1, minScale: 0.75, shadow: 3072, splits: [6.5, 22, 80, 300], soft: true, contact: true, aoSlices: 3, aoSteps: 6, volumeSteps: 24, volumeDiv: 2, blurSamples: 16, grass: 1.35, grassFar: 280, lod: 1.5, aniso: 16, maxTexture: 4096, terrain: 2.6, maxPixels: 8.5e6 },
};
export function qualityFor(name: QualityName, adapter: string, mobile: boolean): Quality {
  if (name !== 'auto') return { ...P[name] };
  if (mobile) return { ...P.low };
  return { ...(/intel|integrated|uhd|iris|swiftshader/i.test(adapter) ? P.medium : P.high) };
}
