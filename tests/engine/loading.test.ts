/** What is fetched when, and what the light way of drawing makes of the shaders. */
import { existsSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { ANYTIME, FIRST, LATER } from '../../src/engine/engine.ts';
import { joinInstances, type InstanceFile } from '../../src/engine/scene.ts';
import { patch } from '../../src/engine/surface.ts';
import { GROUND } from '../../src/engine/wgsl/gbuffer.ts';
import { OBJECTS } from '../../src/engine/wgsl/objects.ts';
import { CHARACTERS } from '../../src/game/roster.ts';

const dir = join(import.meta.dirname, '../../public/assets/models');
describe('model files', () => {
  it.skipIf(!existsSync(dir))('are each fetched at some time, none twice', () => {
    const all = [...FIRST, ...LATER, ...ANYTIME]; expect(new Set(all).size).toBe(all.length); expect(readdirSync(dir).filter(f => f.endsWith('.glb')).map(f => f.slice(0, -4)).filter(f => !all.includes(f))).toEqual([]);
    for (const c of CHARACTERS) expect(all).toContain(c.model);
  });
});
describe('lists of standing things', () => {
  const list = (types: string[], type: number[]): InstanceFile => ({ types, type, count: type.length, pos: type.flatMap((_, i) => [i, i + 1, i + 2]), quat: type.flatMap(() => [0, 0, 0, 1]), scale: type.map(() => 1000), tint: type.map(t => t) });
  it('go on from list to list with the same names', () => {
    const a = list(['oak', 'cone'], [0, 1, 1]), b = list(['cone', 'fan', 'oak'], [1, 0, 2]), j = joinInstances([a, b]); expect(j.count).toBe(6); expect(j.type.map(t => j.types[t])).toEqual(['oak', 'cone', 'cone', 'fan', 'cone', 'oak']); expect(j.pos.slice(9)).toEqual(b.pos); expect([j.quat.length, j.scale.length, j.tint.length]).toEqual([24, 6, 6]);
    expect(a.type).toEqual([0, 1, 1]); expect(joinInstances([]).count).toBe(0);
  });
});
describe('the light way', () => {
  it('leaves thin kinds of ground out, but never all of them', () => {
    const c = patch(GROUND); expect(GROUND).toContain('w[k] < 0.03'); expect(c).not.toContain('w[k] < 0.03'); expect(c.match(/w\[k\] < 0\.11/g)!.length).toBe(GROUND.match(/w\[k\] < 0\.03/g)!.length);
    expect(c.indexOf('{ w[0] = 0.11; }')).toBeGreaterThan(0); expect(c.indexOf('{ w[0] = 0.11; }')).toBeLessThan(c.indexOf('w[k] < 0.11'));
    const o = patch(OBJECTS); expect(o).toContain('@builtin(sample_mask)'); expect(o).toContain('return Shared('); expect(o).not.toContain('fadeOut(i.tint.a');                  // detail levels share the samples of a pixel
    expect(() => patch(GROUND.replace('if (w[3] > 0.5)', 'if (w[3] > 0.6)'))).toThrow();
  });
});
