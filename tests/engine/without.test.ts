/** Leaving parts out of the picture, for the speed test: only what is meant goes, and nothing stays behind afterwards. */
import { afterAll, beforeAll, describe, expect, it } from 'vitest';
import { type Part, partOf, without } from '../../src/engine/without.ts';
import { STEPS } from '../../src/engine/quality.ts';
import { type Bench, bench, canServe } from './webgl.ts';

const PARTS: readonly Part[] = ['shadows', 'things', 'leaves', 'riders', 'ground', 'sea', 'grass', 'rest'];
describe('the names of what is drawn', () => {
  it('tell the parts from each other', () => {
    for (const [name, part] of [['objects instg', 'things'], ['objects instgr', 'things'], ['objects instg2', 'things'], ['objects instgc', 'leaves'], ['objects instgc2', 'leaves'], ['objects dyng', 'riders'], ['objects skingc2', 'riders'], ['terrain', 'ground'], ['road', 'ground'], ['marks', 'ground'], ['grass', 'grass'], ['ocean', 'sea'], ['glass vs_dyn', 'rest'], ['leaves', 'rest'], ['glows', 'rest'], ['something new', 'rest'], ['sky', null]] as const) expect(partOf(name), name).toBe(part);
  });
});

/** A list of commands that only writes down what it is told. */
function notes() {
  const said: string[] = [], pass = () => new Proxy({}, { get: (_, k: string) => (...a: any[]) => { said.push(k === 'setPipeline' ? `use ${a[0].label}` : k === 'executeBundles' ? `bundles ${[...a[0]].map((b: any) => b.label).join('+')}` : k); } });
  return { said, enc: { beginRenderPass: (d: any) => { said.push(`pass ${d.label} ${[...d.colorAttachments].map((c: any) => c.loadOp).join()}`); return pass(); }, beginComputePass: (d: any) => { said.push(`compute ${d?.label}`); return pass(); }, copyTextureToTexture: () => { said.push('copy'); }, copyBufferToBuffer: () => { said.push('bytes'); } } as unknown as GPUCommandEncoder };
}
const pipe = (label: string) => ({ label }) as GPURenderPipeline, colour = [{ view: {} as GPUTextureView, loadOp: 'load' as const, storeOp: 'store' as const }];
/** A small picture the way WebGPU gets it. */
function paint(e: GPUCommandEncoder) {
  const c = e.beginComputePass({ label: 'cull' }); c.setPipeline({ label: 'cull' } as GPUComputePipeline); c.dispatchWorkgroups(1); c.end();
  const once = e.beginRenderPass({ label: 'rings', colorAttachments: colour }); once.setPipeline(pipe('ring land')); once.draw(6); once.end();
  const s = e.beginRenderPass({ label: 'shadow 0', colorAttachments: [] }); s.setPipeline(pipe('objects dyns')); s.draw(3); s.executeBundles([{ label: 'objects instg' }] as GPURenderBundle[]); s.end();
  const p = e.beginRenderPass({ label: 'picture', colorAttachments: colour }); p.setPipeline(pipe('objects dyng')); p.drawIndexed(3); p.drawIndexed(6); p.executeBundles([{ label: 'objects instg' }, { label: 'objects instgc' }] as GPURenderBundle[]); p.setPipeline(pipe('road')); p.drawIndexed(9); p.setPipeline(pipe('grass')); p.drawIndexedIndirect({} as GPUBuffer, 0); p.setPipeline(pipe('sky')); p.draw(3); p.end();
  e.copyTextureToTexture({} as GPUTexelCopyTextureInfo, {} as GPUTexelCopyTextureInfo, [1, 1]); const f = e.beginRenderPass({ label: 'to the screen', colorAttachments: [{ ...colour[0], loadOp: 'clear' }] }); f.setPipeline(pipe('to the screen')); f.draw(3); f.end(); e.copyBufferToBuffer({} as GPUBuffer, 0, {} as GPUBuffer, 0, 16);
}
describe('a list of commands with holes', () => {
  const told = (out: readonly Part[] | null, keeps = false) => { const n = notes(); paint(out ? without(n.enc, new Set(out), keeps) : n.enc); return n.said; };
  it('is the same as without it when nothing is left out', () => { expect(told([])).toEqual(told(null)); });
  it('loses one part and nothing else', () => {
    const all = told([]), gone = (...p: Part[]) => { const l = told(p), left = [...l]; return all.filter(x => { const i = left.indexOf(x); if (i >= 0) left.splice(i, 1); return i < 0; }).sort(); };
    expect(gone('shadows')).toEqual(['bundles objects instg', 'draw', 'use objects dyns']); expect(gone('riders')).toEqual(['drawIndexed', 'drawIndexed', 'use objects dyng']); expect(gone('ground')).toEqual(['drawIndexed', 'use road']); expect(gone('grass')).toEqual(['drawIndexedIndirect', 'use grass']);
    expect(told(['leaves'])).toContain('bundles objects instg'); expect(told(['things'])).toContain('bundles objects instgc'); expect(told(['things', 'leaves']).filter(x => /instg/.test(x))).toEqual(['bundles objects instg']);          // that one is a shadow
  });
  it('is only sky, glow and the way to the screen when all parts are gone', () => { expect(told(PARTS).filter(x => /^(use|draw|bundles o)/.test(x))).toEqual(['use cull', 'use ring land', 'draw', 'use sky', 'draw', 'use to the screen', 'draw']); });
  it('draws nothing of a picture without its passes, only what is painted once and for all goes on; and the screen gets a colour of its own, unless it keeps its picture', () => {
    const once = ['pass rings load', 'use ring land', 'draw', 'end']; expect(told([...PARTS, 'passes'])).toEqual([...once, 'pass to the screen clear', 'end', 'bytes']); expect(told([...PARTS, 'passes'], true)).toEqual([...once, 'bytes']);
  });
});

describe.skipIf(!canServe)('the engine without parts', () => {
  let b: Bench; const drawn = new Map<string, number>();
  beforeAll(async () => {
    b = await bench(['rider_a', 'rider_anim', 'board', 'wagon', 'van', 'pickup', 'grass', 'oak_a', 'oak_b', 'shrubs', 'rocks', 'props'], undefined, 1); const { scene } = b.engine.shared, { begin } = scene, enc = b.engine.g.device.createCommandEncoder(), open = enc.beginRenderPass, known = new Set<unknown>(); let where = '', what = '';
    scene.begin = () => { begin(); const p = b.track.at(320), m = Float32Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, p.x, p.y, p.z, 1); scene.add({ model: 'wagon', m, prev: m }); };
    enc.beginRenderPass = d => { const p = open(d); where = d.label!; if (!known.has(p)) { known.add(p); const { setPipeline, draw, drawIndexed, drawIndexedIndirect } = p, one = () => { const k = `${/shadow/.test(where) ? 'shadow' : /picture/.test(where) ? 'picture' : 'rest'}: ${what}`; drawn.set(k, (drawn.get(k) ?? 0) + 1); }; Object.assign(p, { setPipeline(q: GPURenderPipeline) { what = q.label; setPipeline(q); }, draw(...a: [number]) { one(); draw(...a); }, drawIndexed(...a: [number]) { one(); drawIndexed(...a); }, drawIndexedIndirect(...a: [GPUBuffer, number]) { one(); drawIndexedIndirect(...a); } }); } return p; };
    for (let i = 0; i < 60; i++) b.frame(302.4, i === 0);                                      // until all of the grass around is planted
  }, 60000); afterAll(() => b?.engine.destroy());
  /** Two pictures, because the second shadow box is drawn in every other one. */
  const look = (out: readonly Part[] | null) => { b.engine.without = out && new Set(out); drawn.clear(); b.fake.reset(); b.frame(302.4); b.frame(302.4); const all = new Map(drawn); b.engine.without = null; return all; };
  it('leaves out exactly the parts it is told to', () => {
    const all = look(null); expect(look([])).toEqual(all); const kinds = new Set([...all.keys()].filter(k => k.startsWith('picture')).map(k => partOf(k.slice(9)))); expect(kinds).toEqual(new Set(['things', 'leaves', 'riders', 'ground', 'sea', 'grass', 'rest', null]));
    for (const p of PARTS) { const some = look([p]), gone = [...all.keys()].filter(k => !some.has(k)); expect(gone.length, p).toBeGreaterThan(0); for (const k of all.keys()) expect(some.get(k) ?? 0, `${k} without ${p}`).toBe((p === 'shadows' ? k.startsWith('shadow') : k.startsWith('picture') && partOf(k.slice(9)) === p) ? 0 : all.get(k)); }
    expect(look(null)).toEqual(all); expect(b.errors).toEqual([]);
  });
  it('gives the pixels back when a window that was low, or had no size at all, has grown again', () => {
    const e = b.engine, { quality } = e; e.setQuality({ ...quality, name: 'low' }); let t = 9000; const go = (n: number, w: number, h: number, cut = false) => { for (let i = 0; i < n; i++) { e.resize(w, h); if (e.due(t += 1000 / 60)) b.frame(303, cut && i === 0); } }, area = () => e.drawn[0] * e.drawn[1] / 1e6;
    e.begin({ fps: 30, pixels: 0.92, step: 1 }); go(6, 1600, 720); const full = area(); expect(full).toBeCloseTo(0.92, 1);
    go(20, 1600, 330); expect(area()).toBeLessThan(0.55); go(6, 1600, 720); expect(area()).toBeCloseTo(full, 2); go(6, 0, 0); go(6, 1600, 720); expect(area()).toBeCloseTo(full, 2); go(6, 720, 1600); expect(area()).toBeCloseTo(full, 1); go(6, 1600, 720); expect(area()).toBeCloseTo(full, 1);
    // a speed test that finds much more than was drawn before gets all of it
    e.begin({ fps: 30, pixels: 0.35, step: 1 }); go(6, 2402, 1081); expect(area()).toBeCloseTo(0.35, 1); e.begin({ fps: 30, pixels: 1.25, step: 1 }); go(6, 2402, 1081); expect(area()).toBeCloseTo(1.25, 1);
    e.setQuality(quality); e.resize(1280, 720); expect(b.errors).toEqual([]);
  });
  it('can prepare everything and draw nothing', () => { expect(look([...PARTS, 'passes']).size).toBe(0); const n = (k: string) => b.fake.calls.get(k) ?? 0; expect(n('drawElementsInstanced') + n('drawElements') + n('drawArraysInstanced') + n('blitFramebuffer') + n('clear')).toBe(0); expect(n('bufferSubData')).toBeGreaterThan(4); expect(n('texSubImage2D')).toBeGreaterThan(0); });
  it('draws as it is told while somebody measures, and the controller goes on from what was found', () => {
    const e = b.engine, share = () => { const [w, h] = e.drawn; return Math.sqrt(w * h / STEPS[e.step].maxPixels); }, { quality } = e, how = { ...quality, name: 'low' }; e.setQuality(how); e.resize(4000, 2000); const [w, h] = [2323, 1162], go = (n: number) => { for (let i = 0; i < n; i++) { expect(e.due(i * 1000 / 60)).toBe(true); b.frame(303); e.resize(4000, 2000); } };
    e.fix({ step: 1, scale: 0.5 }); go(3); expect(e.step).toBe(1); expect(share()).toBeCloseTo(0.5, 2); expect(e.scale).toBeCloseTo(0.5, 2); go(80); expect(share()).toBeCloseTo(0.5, 2); e.fix({ step: 1, scale: 1 }); go(1); expect(share()).toBeCloseTo(1, 1);
    e.fix({ step: 9, scale: 7 }); go(2); expect(e.step).toBe(STEPS.length - 1); expect(e.drawn[0] * e.drawn[1]).toBeGreaterThan(0.9 * Math.min(w * h, STEPS[3].maxPixels)); expect(e.quality.lod).toBe(STEPS[3].lod);
    e.begin({ fps: 30, pixels: 0.7, step: 2 }); expect(e.found).toMatchObject({ fps: 30, pixels: 0.7, step: 2 }); expect(e.due(5000)).toBe(true); b.frame(303); e.resize(4000, 2000); expect(e.due(5016.7)).toBe(false); expect(e.due(5033.4)).toBe(true); b.frame(303); expect(e.drawn[0] * e.drawn[1] / 1e6).toBeCloseTo(0.7, 1); expect(e.step).toBe(2);
    e.setQuality(quality); e.resize(1280, 720); expect(b.errors).toEqual([]);
  });
});
