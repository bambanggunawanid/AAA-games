/** The evening's light: directions, colours of dusk, and that the maps baked for one height of the sun belong to the engine's. */
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { computeSky, halves, openSky, packSkies, skyInPieces, SKY_H, SKY_W } from '../../src/engine/atmosphere.ts';
import { EVENING, MOON, NIGHT, SHADOW_LENGTH, SUN, dusk } from '../../src/engine/evening.ts';
import { decodePng } from '../../src/engine/files.ts';

/** Words that stand in a PNG beside the picture. */
function notes(file: string): Record<string, string> {
  const b = readFileSync(file), out: Record<string, string> = {}; for (let p = 8; p < b.length;) { const n = b.readUInt32BE(p), kind = b.toString('latin1', p + 4, p + 8); if (kind === 'tEXt') { const [k, v] = b.toString('latin1', p + 8, p + 8 + n).split('\0'); out[k] = v; } p += n + 12; } return out;
}
const degrees = (y: number) => Math.asin(y) * 180 / Math.PI, map = join(import.meta.dirname, '../../public/assets/world/sunvis.png');

describe('the evening', () => {
  it('has sun and moon above the same place at sea, the moon high enough to light the road', () => {
    for (const d of [SUN, MOON]) { const flat = Math.hypot(d[0], d[2]); expect(Math.hypot(...d)).toBeCloseTo(1, 6); expect(d[0] / flat).toBeCloseTo(-0.951, 3); expect(d[2] / flat).toBeCloseTo(0.309, 3); }
    expect(degrees(SUN[1])).toBeCloseTo(EVENING.height, 5); expect(degrees(MOON[1])).toBeCloseTo(11.5, 5); expect(Number(SHADOW_LENGTH)).toBeCloseTo(Math.hypot(SUN[0], SUN[2]) / SUN[1], 2);
  });
  it.skipIf(!existsSync(map))('casts the shadows of the hills from the same height: after a change run art/world/evening.py', () => { expect(Number(notes(map).sunHeight)).toBeCloseTo(EVENING.height, 2); });
  it('colours the sky everywhere, without holes and without steps', () => {
    for (let el = -90; el <= 90; el += 3) for (let off = 0; off <= 180; off += 5) { const c = dusk(el, off), d = dusk(el + 1, off + 1); for (let k = 0; k < 3; k++) { expect(c[k]).toBeGreaterThan(0.4); expect(c[k]).toBeLessThan(1.3); expect(Math.abs(c[k] - d[k])).toBeLessThan(0.05); } }
    const [r, g, b] = dusk(2, 5); expect(r).toBeGreaterThan(g); expect(g).toBeGreaterThan(b);                                 // orange beside the sun
  });
  const baked = join(import.meta.dirname, '../../public/assets/world/sky.png');
  it.skipIf(!existsSync(baked))('finds both skies in a file, as they come out of the formulas: after a change run tools/bake-sky.mjs', { timeout: 30000 }, async () => {
    const b = readFileSync(baked), p = await decodePng(b.buffer.slice(b.byteOffset, b.byteOffset + b.length) as ArrayBuffer); for (const [sun, haze] of [[SUN, EVENING.haze], [MOON, NIGHT.haze]] as const) {
      const a = computeSky(sun, { haze }), s = openSky(p, sun, haze)!; expect(s).not.toBeNull(); let worst = 0; for (let i = 0; i < a.lut.length; i++) worst = Math.max(worst, Math.abs(s.lut[i] - a.lut[i]) / Math.max(a.lut[i], 2 ** -16)); expect(worst).toBeLessThan(2e-4);
      // the card keeps ten bits behind the point: it gets the same numbers, or the ones next to them
      const x = halves(a.lut), y = halves(s.lut); let off = 0; for (let i = 0; i < x.length; i++) off = Math.max(off, Math.abs(x[i] - y[i])); expect(off).toBeLessThanOrEqual(1); for (const k of ['sh', 'sunE', 'zenithE', 'cloudE', 'fogBeta'] as const) for (let i = 0; i < a[k].length; i++) expect(s[k][i], k).toBeCloseTo(a[k][i], 5);
    }
    expect(openSky(p, SUN, EVENING.haze + 0.1)).toBeNull(); expect(openSky(p, [0, 1, 0], EVENING.haze)).toBeNull(); expect(openSky({ ...p, ch: 1 }, SUN, EVENING.haze)).toBeNull();
    const own = computeSky([0, 1, 0], { haze: 1 }), again = openSky({ w: SKY_W, h: SKY_H + 1, ch: 3, data: packSkies([{ sun: [0, 1, 0], haze: 1, sky: own }]) }, [0, 1, 0], 1)!; expect(again.lut[SKY_W * SKY_H * 4 - 4]).toBeCloseTo(own.lut[SKY_W * SKY_H * 4 - 4], 3);
  });
  it('is the same whether the sky is worked out at once or in pieces', { timeout: 30000 }, () => {
    const a = computeSky(MOON, { haze: 2 }), w = skyInPieces(MOON, { haze: 2 }); let n = 0, longest = 0; for (;;) { const t = performance.now(), r = w.next(); longest = Math.max(longest, performance.now() - t); if (r.done) { expect(r.value.lut).toEqual(a.lut); expect(r.value.sunE).toEqual(a.sunE); expect(r.value.sh).toEqual(a.sh); break; } n++; }
    expect(n).toBeGreaterThan(300); expect(a.lut.length).toBe(SKY_W * SKY_H * 4); expect(a.lut.every(Number.isFinite)).toBe(true); if (process.env.TELL) process.stderr.write(`${n} pieces, the longest ${longest.toFixed(1)} ms\n`);
  });
});
