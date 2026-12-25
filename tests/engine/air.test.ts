import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import { qualityFor } from '../../src/engine/quality.ts';
import { DEPTHS, GROUND } from '../../src/engine/wgsl/gbuffer.ts';

describe('richer High and Ultra', () => {
  it('leaves Low without anything new', () => {
    const q = qualityFor('low', '', false); expect([q.bounce, q.mirror, q.lampShadows, q.air, q.relief]).toEqual([0, 0, 0, 0, 0]); expect([q.grass, q.grassFar, q.lod, q.shadow, q.terrain]).toEqual([0.4, 60, 0.45, 1024, 1.35]);
  });
  it('has one picture below Low, for devices that run out of memory: the same way of drawing, half as large pictures, a part of the land', () => {
    const { name, whole, maxTexture, ...same } = qualityFor('least', '', true), { name: _, whole: all, maxTexture: full, ...low } = qualityFor('low', '', true); expect(same).toEqual(low); expect([name, whole, all]).toEqual(['least', false, true]); expect(maxTexture).toBe(full / 2);
    for (const mobile of [true, false]) expect(qualityFor('auto', '', mobile).whole).toBe(true);          // nobody gets it without need
  });
  it('gives every step up at least as much of everything', () => {
    const l = (['low', 'medium', 'high', 'ultra'] as const).map(n => qualityFor(n, '', false));
    for (const k of ['shadow', 'aoSlices', 'aoSteps', 'volumeSteps', 'blurSamples', 'grass', 'grassFar', 'lod', 'aniso', 'maxTexture', 'terrain', 'sea', 'air', 'relief', 'bounce', 'mirror', 'lampShadows'] as const) for (let i = 1; i < 4; i++) expect(l[i][k], k).toBeGreaterThanOrEqual(l[i - 1][k]);
  });
  it('knows a depth for every kind of ground the marching can meet', () => {
    const tiles = GROUND.match(/const TILE = array<f32, 7>\(([^)]*)\)/)![1].split(','), deep = DEPTHS.match(/const DEEP = array<f32, 6>\(([^)]*)\)/)![1].split(',').map(Number);
    expect(tiles).toHaveLength(7); expect(deep).toHaveLength(6); for (const d of deep) { expect(d).toBeGreaterThan(0.005); expect(d).toBeLessThan(0.2); }
  });
  it('keeps the parts of the picture that the pieces in the air stand for apart', () => {
    const src = readFileSync('src/engine/air.ts', 'utf8'), sum = (s: string) => [...s.matchAll(/: (0\.\d+)/g)].reduce((a, m) => a + Number(m[1]), 0), leaves = Number(src.match(/LEAVES = (0\.\d+)/)![1]);
    expect(sum(src.match(/const DAY = \{([^}]*)\}/)![1]) + leaves).toBeLessThanOrEqual(1.0001); expect(sum(src.match(/NIGHT = \{([^}]*)\}/)![1]) + leaves).toBeLessThanOrEqual(1.0001);
  });
});
