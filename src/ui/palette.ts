/** Curated rider colours: sun-bleached cloth, suede and paint that sit well in low golden light. */
import { characterOf } from '../game/roster.ts';
import type { Appearance } from '../net/types.ts';

export interface Swatch { name: string; color: number }
export type ColorPart = 'shirt' | 'pants' | 'helmet' | 'shoes' | 'skin' | 'hair' | 'wheels';

const list = (...s: [string, number][]): readonly Swatch[] => s.map(([name, color]) => ({ name, color }));

export const palette: Record<ColorPart, readonly Swatch[]> = {
  shirt: list(['Cream', 0xeee4d0], ['Sand', 0xd6bb90], ['Marigold', 0xdc9c34], ['Rust', 0xb5532e], ['Oxblood', 0x74302a], ['Sage', 0x8f9d7c], ['Kelp', 0x4a5a42], ['Tide', 0x5d7f92], ['Dusk blue', 0x34425c], ['Washed black', 0x383634]),
  pants: list(['Washed indigo', 0x4c6084], ['Raw indigo', 0x2c3852], ['Faded denim', 0x8a9fb4], ['Stone', 0xcdc3ad], ['Khaki', 0xb39c70], ['Olive', 0x5f6342], ['Rust cord', 0x8d4d2e], ['Slate', 0x5a5f66], ['Washed black', 0x353433]),
  helmet: list(['Bone', 0xe9e0cc], ['Poppy', 0xd9551f], ['Road yellow', 0xe4aa30], ['Oxblood', 0x702a24], ['Sky', 0x8fb3c4], ['Tide', 0x3f6c7c], ['Forest', 0x38523f], ['Gunmetal', 0x50545a], ['Black', 0x2a2928]),
  shoes: list(['Tobacco', 0x8b5c37], ['Sand', 0xc4a578], ['Chalk', 0xe4dece], ['Mustard', 0xbf8b2e], ['Brick', 0x8f3d2c], ['Moss', 0x5b6442], ['Navy', 0x313e5a], ['Grey', 0x8b8984], ['Black', 0x2d2b29]),
  skin: list(['Porcelain', 0xf0d2ba], ['Fair', 0xe6bd9d], ['Light tan', 0xd5a580], ['Tan', 0xbf8a63], ['Bronze', 0xa4714c], ['Brown', 0x845538], ['Deep brown', 0x633f2b], ['Ebony', 0x472e21]),
  hair: list(['Black', 0x262220], ['Dark brown', 0x3f2d22], ['Chestnut', 0x613f29], ['Auburn', 0x7d4125], ['Copper', 0xa65c2d], ['Dark blond', 0x9c794a], ['Sun-bleached', 0xcfb181], ['Silver', 0xb9b6b0], ['Faded teal', 0x4f8080]),
  wheels: list(['Blood orange', 0xe4562a], ['Road yellow', 0xf0b52f], ['Rose', 0xd98583], ['Sea glass', 0x70b9a8], ['Sky', 0x6f9ec2], ['Plum', 0x714870], ['Bone', 0xe8dec8], ['Black', 0x2e2d2c]),
};

/** What the two from far away may choose from: skins no human has, suits that swallow light, and things that glow. */
const alien: Record<ColorPart, readonly Swatch[]> = {
  shirt: list(['Hull grey', 0x5a6070], ['Void', 0x23242e], ['Deep violet', 0x3d2f5c], ['Reef', 0x1f4a4c], ['Moss', 0x46532f], ['Copper', 0x8a5a38], ['Bone', 0xd8d0bc]),
  pants: list(['Hull grey', 0x5a6070], ['Void', 0x23242e], ['Deep violet', 0x3d2f5c], ['Reef', 0x1f4a4c], ['Moss', 0x46532f], ['Copper', 0x8a5a38], ['Bone', 0xd8d0bc]),
  helmet: list(['Violet', 0x7c5cff], ['Cyan', 0x3fd0e0], ['Acid', 0x9be04a], ['Ember', 0xff8a3c], ['Coral', 0xf0586c], ['Pearl', 0xe6e2f0], ['Void', 0x23242e]),
  shoes: list(['Void', 0x22242c], ['Hull grey', 0x5a6070], ['Copper', 0x8a5a38], ['Bone', 0xd8d0bc], ['Deep violet', 0x3d2f5c]),
  skin: list(['Lagoon', 0x86bfae], ['Swamp', 0x7d9a4c], ['Dusk', 0x8a7fc0], ['Ash', 0xa7aab0], ['Clay', 0xb0785c], ['Ink', 0x3c5470], ['Rose', 0xc490a0]),
  hair: list(['Void', 0x22262f]),
  wheels: list(['Violet', 0x7c5cff], ['Cyan', 0x3fd0e0], ['Acid', 0x9be04a], ['Ember', 0xff8a3c], ['Coral', 0xf0586c], ['Pearl', 0xe6e2f0]),
};
const distance = (a: number, b: number): number => { const r = (a >> 16) - (b >> 16), g = (a >> 8 & 255) - (b >> 8 & 255), l = (a & 255) - (b & 255); return 2 * r * r + 4 * g * g + 3 * l * l; };

/** The shelf for one character: what this one wears out of the box comes first and takes the place of its closest neighbour. */
export function swatchesFor(who: number, part: ColorPart): readonly Swatch[] {
  const c = characterOf(who), own = c.outfit[part], shelf = (c.team === 'alien' ? alien : palette)[part], twin = shelf[nearest(shelf, own)];
  return [{ name: distance(twin.color, own) < 900 ? twin.name : 'As usual', color: own }, ...shelf.filter(s => s !== twin)];
}

/** The rider of the art direction: cream shirt, washed jeans, suede shoes, orange wheels. */
export const defaultLook: Appearance = {
  who: 0, gear: 0, shirt: 0xeee4d0, pants: 0x4c6084, helmet: 0x2a2928, shoes: 0x8b5c37, skin: 0xd5a580, hair: 0x3f2d22, board: 0, wheels: 0xe4562a,
};

/** Index of the closest swatch, so a look from an older version or another player still marks something. */
export function nearest(swatches: readonly Swatch[], color: number): number {
  let best = 0, least = Infinity;
  for (let i = 0; i < swatches.length; i++) { const d = distance(swatches[i].color, color); if (d < least) { least = d; best = i; } }
  return best;
}
