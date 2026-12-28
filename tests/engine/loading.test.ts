/** What is fetched when, and what the light way of drawing makes of the shaders. */
import { existsSync, readdirSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { ANYTIME, FIRST, LATER } from '../../src/engine/engine.ts';
import { program } from '../../src/engine/files.ts';
import { casters, modelPath, type Material, type Prim } from '../../src/engine/models.ts';
import { joinInstances, type InstanceFile } from '../../src/engine/scene.ts';
import { patch } from '../../src/engine/surface.ts';
import { MATHS } from '../../src/engine/wgsl/common.ts';
import { GROUND } from '../../src/engine/wgsl/gbuffer.ts';
import { OBJECTS } from '../../src/engine/wgsl/objects.ts';
import { CHARACTERS } from '../../src/game/roster.ts';

const dir = join(import.meta.dirname, '../../public/assets/models');
describe('model files', () => {
  it.skipIf(!existsSync(dir))('are each fetched at some time, none twice', () => {
    const all = [...FIRST, ...LATER, ...ANYTIME]; expect(new Set(all).size).toBe(all.length); expect(readdirSync(dir).filter(f => f.endsWith('.glb')).map(f => f.slice(0, -4)).filter(f => !all.includes(f))).toEqual([]);
    for (const c of CHARACTERS) expect(all).toContain(c.model);
  });
  it('are found as .glb and, on hosted pages, as .gltf', () => {
    const at = (...there: string[]) => modelPath({ has: p => there.includes(p) }, 'crowd'); expect(at('models/crowd.glb')).toBe('models/crowd.glb'); expect(at('models/crowd.gltf')).toBe('models/crowd.gltf'); expect(at('models/street.glb')).toBeUndefined();
  });
});
describe('the translator for browsers without WebGPU', () => {
  it('comes as a program or, on hosted pages, as text', async () => {
    const all = Uint8Array.from({ length: 5000 }, (_, i) => i * 31 & 255), text = Buffer.from(all).toString('base64').match(/.{1,1000}/g)!, asked: string[] = [];
    const at = (...there: string[]) => ({ has: (p: string) => there.includes(p), bytes: async (p: string) => { asked.push(p); return all.slice().buffer; }, json: async <T,>(p: string) => { asked.push(p); return text as T; } });
    expect(new Uint8Array(await program(at('gl/naga.wasm'), 'gl/naga'))).toEqual(all); expect(new Uint8Array(await program(at('gl/naga.json'), 'gl/naga'))).toEqual(all); await program(at(), 'gl/naga'); expect(asked).toEqual(['gl/naga.wasm', 'gl/naga.json', 'gl/naga.wasm']);
  });
});
describe('lists of standing things', () => {
  const list = (types: string[], type: number[]): InstanceFile => ({ types, type, count: type.length, pos: type.flatMap((_, i) => [i, i + 1, i + 2]), quat: type.flatMap(() => [0, 0, 0, 1]), scale: type.map(() => 1000), tint: type.map(t => t) });
  it('go on from list to list with the same names', () => {
    const a = list(['oak', 'cone'], [0, 1, 1]), b = list(['cone', 'fan', 'oak'], [1, 0, 2]), j = joinInstances([a, b]); expect(j.count).toBe(6); expect(j.type.map(t => j.types[t])).toEqual(['oak', 'cone', 'cone', 'fan', 'cone', 'oak']); expect(j.pos.slice(9)).toEqual(b.pos); expect([j.quat.length, j.scale.length, j.tint.length]).toEqual([24, 6, 6]);
    expect(a.type).toEqual([0, 1, 1]); expect(joinInstances([]).count).toBe(0);
  });
});
describe('what throws a shadow', () => {
  const mat = (o: Partial<Material> = {}) => ({ name: 'm', cutout: false, twoSided: false, glass: false, rock: false, foliage: false, still: true, order: 1, ...o }) as Material, prim = (first: number, count: number, m: Material, base = 0): Prim => ({ first, count, base, mat: m });
  it('is drawn in one go where no picture and no movement is needed', () => {
    const a = mat(), b = mat({ name: 'b' }), leaf = mat({ cutout: true, foliage: true, still: false }), glass = mat({ glass: true }), fan = mat({ still: false });
    expect(casters([prim(0, 30, a), prim(30, 12, b), prim(42, 6, a)]).map(p => [p.first, p.count])).toEqual([[0, 48]]);
    expect(casters([prim(0, 30, a), prim(30, 12, b), prim(42, 9, leaf), prim(51, 3, leaf), prim(54, 6, glass)]).map(p => [p.first, p.count, p.mat])).toEqual([[0, 42, a], [42, 9, leaf], [51, 3, leaf]]);
    expect(casters([prim(0, 30, a), prim(36, 12, b)]).length).toBe(2); expect(casters([prim(0, 30, a), prim(30, 12, b, 7)]).length).toBe(2); expect(casters([prim(0, 3, fan), prim(3, 3, a)]).length).toBe(2);       // a gap, another vertex, people who cheer
    const list = [prim(0, 30, a), prim(30, 12, b)]; casters(list); expect(list[0].count).toBe(30);
  });
});
describe('the light way', () => {
  it('knows as much of the ground as the full one, because it is painted only once; noise comes out of a picture, and finer levels are left alone', () => {
    const c = patch(GROUND); expect(GROUND).toContain(' * exp2(frame.wind.w)'); expect(c).toBe(GROUND.replaceAll(' * exp2(frame.wind.w)', '')); const m = patch(MATHS); expect(m).toMatch(/fn vnoise\(p: vec2f\) -> f32 \{ return textureSampleLevel\(blueNoise/); expect(m).toMatch(/fn fbm2\(p: vec2f\) -> f32 \{ return textureSampleLevel\(blueNoise/);
    const o = patch(OBJECTS); expect(o).toContain('@builtin(sample_mask)'); expect(o).toContain('return Shared('); expect(o).not.toContain('fadeOut(i.tint.a');                  // detail levels share the samples of a pixel
    expect(() => patch(OBJECTS.replace('return covered(gOut(', 'return gOut('))).toThrow();
  });
});
