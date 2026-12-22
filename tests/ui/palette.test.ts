import { describe, expect, it } from 'vitest';
import { defaultLook, nearest, palette, type ColorPart } from '../../src/ui/palette.ts';

const parts = Object.keys(palette) as ColorPart[];

describe('palette', () => {
  it('offers 8 to 10 named, different colours per part', () => {
    for (const p of parts) {
      expect(palette[p].length, p).toBeGreaterThanOrEqual(8);
      expect(palette[p].length, p).toBeLessThanOrEqual(10);
      expect(new Set(palette[p].map(s => s.name)).size, p).toBe(palette[p].length);
      expect(new Set(palette[p].map(s => s.color)).size, p).toBe(palette[p].length);
    }
  });
  it('stays away from pure black and white, which no cloth has in evening light', () => {
    for (const p of parts) for (const { name, color } of palette[p]) for (const shift of [16, 8, 0]) {
      expect(color >> shift & 255, `${p} ${name}`).toBeGreaterThanOrEqual(0x1e);
      expect(color >> shift & 255, `${p} ${name}`).toBeLessThanOrEqual(0xf2);
    }
  });
  it('starts with a look that is on the list', () => {
    for (const p of parts) expect(palette[p].some(s => s.color === defaultLook[p]), p).toBe(true);
  });
  it('finds the closest swatch for a colour that is not on the list', () => {
    palette.shirt.forEach((s, i) => { expect(nearest(palette.shirt, s.color)).toBe(i); });
    expect(palette.wheels[nearest(palette.wheels, 0xff5500)].name).toBe('Blood orange');
    expect(palette.pants[nearest(palette.pants, 0x000000)].name).toBe('Washed black');
  });
});
