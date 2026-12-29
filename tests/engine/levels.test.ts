/** Which level of a model is drawn from where, in the light way. */
import { describe, expect, it } from 'vitest';
import { ladder, levelAt } from '../../src/engine/levels.ts';
import { RANGES, levelsOf } from '../../src/engine/scene.ts';

/** Pixels that something `miss` metres beside its place is off, `d` units away, on a common phone. */
const off = (miss: number, d: number, wide = 0) => miss * 1484 / Math.max(2, d - wide * 2.12);
/** The level that a thing shows at a distance. */
const at = ({ take, ends }: { take: number[]; ends: number[] }, d: number) => take[ends.findIndex(e => d < e)];
const ROCK = [[4000, 0], [1000, 0.011], [440, 0.021], [220, 0.026], [100, 0.039], [38, 0.081], [13, 0.29]].map(([tris, miss]) => ({ tris, miss })), box = (w: number, h: number) => ({ min: [-w, 0, -w] as [number, number, number], max: [w, h, w] as [number, number, number] });

describe('levels of what moves', () => {
  it('get coarser as soon as nobody can see it, never finer than asked for, and go no further than there are any', () => {
    const miss = [0, 0.004, 0.008, 0.016, 0.032]; let last = 0; for (let d = 0.5; d < 400; d *= 1.05) { const l = levelAt(miss, 0, d); expect(l).toBeGreaterThanOrEqual(last); expect(off(miss[l], d) <= 1.3 || l === 0).toBe(true); if (l < 4) expect(off(miss[l + 1], d)).toBeGreaterThan(1.3); last = l; } expect(last).toBe(4);
    expect(levelAt(miss, 2, 0)).toBe(2); expect(levelAt([0], 0, 1e9)).toBe(0);
  });
});

describe('levels of what stands still', () => {
  it('are four at most, each ends farther away than the one before, and the last where the thing vanishes', () => {
    for (const gone of [70, 420, 2500, 16000]) for (const wide of [0.5, 3, 12]) { const { take, ends } = ladder(ROCK, gone, wide); expect(take.length).toBeLessThanOrEqual(4); expect(ends).toHaveLength(take.length); expect(ends.at(-1)).toBe(gone); for (let i = 1; i < take.length; i++) { expect(take[i]).toBeGreaterThan(take[i - 1]); expect(ends[i]).toBeGreaterThan(ends[i - 1]); } }
  });
  it('save triangles without being seen to: none is taken before its roughness has melted into the picture', () => {
    const l = ladder(ROCK, 420, 1); for (let d = 17; d < 420; d *= 1.07) expect(off(ROCK[at(l, d)].miss, d, 1), `${d.toFixed(0)}: level ${at(l, d)}`).toBeLessThan(1.31 * 1.12);
    expect(ROCK[at(l, 17)].tris).toBeLessThanOrEqual(1000); expect(ROCK[at(l, 100)].tris).toBeLessThanOrEqual(100); expect(ROCK[at(l, 400)].tris).toBeLessThanOrEqual(38);
  });
  it('leave out what is no better than the next one, and what is only good where the thing has vanished long ago', () => {
    expect(ladder([{ tris: 1000, miss: 0 }, { tris: 990, miss: 0.0001 }, { tris: 60, miss: 0.0005 }], 400, 1).take).toEqual([2]); expect(ladder([{ tris: 500, miss: 0 }, { tris: 20, miss: 2 }], 200, 1).take).toEqual([0]);
  });
  it('keep a bridge as fine as it is while somebody rides on it, and a barn only while he stands before it', () => {
    const big = [{ tris: 40000, miss: 0 }, { tris: 8000, miss: 0.15 }, { tris: 3000, miss: 0.35 }], l = levelsOf('bridge', { miss: big.map(x => x.miss), lods: big, ...box(80, 8) }, [260, 9000]); expect(at(l, 5)).toBe(0); expect(at(l, 80 * 2.12)).toBe(0); expect(at(l, 5000)).toBe(2);
    const barn = levelsOf('barn', { miss: [0, 0.02, 0.07], lods: [{ tris: 10000 }, { tris: 1700 }, { tris: 400 }], ...box(8, 6) }, [48, 170, 5000]); expect(at(barn, 8 * 2.12 + 10)).toBe(0); expect(at(barn, 8 * 2.12 + 30)).toBe(1); expect(at(barn, 400)).toBe(2);
  });
  it('are those of the file, at their old distances, where nobody has measured them', () => {
    const lods = (n: number) => Array.from({ length: n }, () => ({ tris: 100 })); expect(levelsOf('pampas', { lods: lods(3), ...box(1, 2) }, [9, 30, 380])).toEqual({ take: [0, 1, 2], ends: [9, 30, 380] }); expect(levelsOf('tent', { lods: lods(1), ...box(1, 2) }, [26, 90, 900])).toEqual({ take: [0], ends: [900] });
    expect(levelsOf('oak_a', { lods: lods(4), ...box(5, 9) }, [24, 62, 150, 9000])).toEqual({ take: [0, 1, 2, 3], ends: [24, 62, 150, 9000] });
    for (const [re, r] of RANGES) for (let i = 1; i < r.length; i++) expect(r[i], String(re)).toBeGreaterThan(r[i - 1]);
  });
});
