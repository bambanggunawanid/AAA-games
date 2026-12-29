/** The light of the evening, all in one place: how low the sun stands, how much of it dazzles and how bright the eye makes the picture. The night has its own numbers.
 *  `world/sunvis.png` and `world/light.png` are baked for this height: art/world/evening.py makes them again after a change (it reads the height from here), and tools/bake-sky.mjs the skies, also after one of the haze.
 *  The clouds (art/world/sky.py) keep the light of a slightly higher sun, in which they glow more. */
import { type V3, v3 } from './math.ts';

export const EVENING = {
  height: 5.5,                  // degrees above the sea
  haze: 1.5,                    // dust in the air: more makes the sky around the sun wider and whiter
  beam: 0.65,                   // share of the direct sunlight that comes through; the sky keeps its own light, so shadows get softer with less
  disc: 2.6,                    // brightness of the sun itself, in parts of the sunlight; its glow on the lens follows
  ring: 0.2, aureole: 0.04,     // the close and the wide shine around it
  flare: 0.1,                   // star and ghosts on the lens
  roll: 1.3, rich: 1.12,        // how softly the brightest sky rolls off instead of burning out, and how much colour it keeps
  dusk: 1,                      // 0..1: orange around the sun, a rosy rim opposite, deeper and a little violet above
  clouds: 0.1,                  // how much of its colour the sunlight on clouds loses
  gloss: 0.5,                   // the strip of light that a low sun draws on flat ground
  glint: 0.35,                  // the brightest that the sea mirrors the sun, in parts of the sunlight
  white: 0.08,                  // how far bright things lose their colour on the film
  key: 0.215,                   // middle brightness of the picture
  least: 0.5, most: 2.7,        // how far the eye closes and opens
  calm: 0.85,                   // a wide bright sky holds it back: the brightest sixth of the picture stays below this
} as const;

const towards = (height: number): V3 => { const up = height * Math.PI / 180, flat = Math.hypot(0.932, 0.303); return v3.norm([-0.932 / flat * Math.cos(up), Math.sin(up), 0.303 / flat * Math.cos(up)]); };
/** Colour of the evening sky on top of what the air alone would give: `el` above the horizon and `off` the sun, both in degrees. */
export function dusk(el: number, off: number): V3 {
  const s = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); }, near = Math.exp(-((off / 30) ** 2)), high = s(3, 48, el) * (1 - 0.6 * near), rim = (1 - near) * (1 - s(2, 17, el)), k = EVENING.dusk;
  return [0, 1, 2].map(i => 1 + k * ([0.04, -0.20, -0.24][i] * near + [-0.24, -0.33, -0.25][i] * high + [0.13, -0.04, -0.03][i] * rim)) as V3;
}
/** Directions to the sun, over the sea, and to the moon, which stands above the same place, but higher: it has to light the road. */
export const SUN: V3 = towards(EVENING.height), MOON: V3 = towards(11.5);
/** The air at night. */
export const NIGHT = { haze: 2 } as const;
/** How much longer than high a shadow is, as a number for shaders. */
export const SHADOW_LENGTH = (1 / Math.tan(EVENING.height * Math.PI / 180)).toFixed(3);
