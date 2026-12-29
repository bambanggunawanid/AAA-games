/** The light way of drawing darkens the edges behind the numbers itself. It has to look like the gradients of the style sheet, which the full way still uses. */
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { edges, ramps } from '../../src/ui/edges.ts';

const css = readFileSync(new URL('../../src/ui/ui.css', import.meta.url), 'utf8');
/** The three gradients of `.dk::before` in the order in which they stand there: every screen, low ones, upright ones. */
const gradients = [...css.matchAll(/linear-gradient\((rgb\(var\(--dark\) \/ [\s\S]*?\))\); }/g)].map(m => m[1]);
/** How dark a gradient is at `y`, a share of the height, by the text of the style sheet. */
function byText(text: string, y: number, height: number, rem: number): number {
  const parts = text.match(/(?:rgb\([^/]*\/ [\d.]+\)|transparent)[^,]*?(?=,\s|$)/g)!, stops = parts.map((p, i) => {
    const dark = p.startsWith('transparent') ? 0 : Number(/\/ ([\d.]+)\)/.exec(p)![1]), at = /calc\(100% - ([\d.]+)rem\)/.exec(p), r = /([\d.]+)rem/.exec(p), c = / ([\d.]+)%/.exec(p);
    return { dark, at: at ? 1 - Number(at[1]) * rem / height : r ? Number(r[1]) * rem / height : c ? Number(c[1]) / 100 : i ? 1 : 0 };
  });
  const k = stops.findIndex(s => s.at > y), b = stops[k < 0 ? stops.length - 1 : k], a = stops[Math.max(0, (k < 0 ? stops.length : k) - 1)]; return b.at === a.at ? b.dark : a.dark + (b.dark - a.dark) * (y - a.at) / (b.at - a.at);
}
const drawn = (w: number, h: number, y: number) => { const r = ramps(w, h); return r.top + r.from.reduce((sum, from, i) => sum + r.more[i] * Math.min(1, Math.max(0, (y - from) / r.long[i])), 0); };

describe('the dark edges of a ride', () => {
  it('has found all three gradients', () => { expect(gradients.length).toBe(3); });
  for (const [name, w, h, k] of [['a computer', 1920, 1080, 0], ['a tablet', 1280, 800, 0], ['a phone held sideways', 800, 360, 1], ['a small one', 640, 320, 1], ['a phone held upright', 390, 844, 2], ['an upright tablet', 800, 1280, 2]] as const) it(`are the same in the picture and in the page on ${name}`, () => {
    const rem = Math.min(40, Math.max(13, 7 + h / 100)); for (let y = 0.002; y < 1; y += 0.013) expect(drawn(w, h, y)).toBeCloseTo(byText(gradients[k], y, h, rem), 2);
  });
  it('come in one table for the last pass', () => {
    const t = edges(800, 360, 0.5, 0.25); expect([t[1], t[2]]).toEqual([0.25, 0.5]); expect(t[0]).toBeCloseTo(0.4); let dark = t[0]; const y = 0.1; for (let i = 0; i < 4; i++) dark += t[12 + i] * Math.min(1, Math.max(0, (y - t[4 + i]) * t[8 + i])); expect(dark).toBeCloseTo(drawn(800, 360, y), 5);
  });
});
describe('the words of the style sheet', () => {
  it('mean one thing each: what is reckoned with is always a length', () => {
    const text = css.replace(/\/\*[\s\S]*?\*\//g, ''), values = (n: string) => [...text.matchAll(new RegExp(`--${n}:\\s*([^;}]+)`, 'g'))].map(m => m[1]), used = new Set([...text.matchAll(/[\s{;](?:width|height|top|left|right|bottom|gap|inset|margin|padding)[\w-]*:([^;}]+)/g)].flatMap(m => [...m[1].matchAll(/var\(--([\w-]+)/g)].map(x => x[1])));
    expect(used.has('wide') && used.has('side')).toBe(true); for (const n of used) for (const v of values(n)) expect(v, `--${n}`).not.toMatch(/rgb|,\s*0\s/);
  });
});
