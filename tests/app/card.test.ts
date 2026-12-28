/** Asking the card how long it works: which commands go between which marks, and what becomes of the answers. */
import { describe, expect, it } from 'vitest';
import { type Work, createCard, withGl, withGpu } from '../../src/app/card.ts';
import type { Gpu } from '../../src/engine/gpu.ts';
import { ALL_EXTENSIONS, fakeGl } from '../engine/webgl.ts';
import { createGl } from '../../src/engine/gl/device.ts';

const CLOCK = 'EXT_disjoint_timer_query_webgl2', ask = (card: ReturnType<typeof withGl>, chew: number, n: number, picture: () => void) => new Promise<Work>(ok => card.time(chew, next => { for (let i = 0; i < n; i++) { picture(); next(); } }, ok));
/** WebGL that takes a while: the fence comes down after `asks` questions, and every question to the clock says 3 ms. */
function slow(o: { clock?: boolean; asks?: number; disjoint?: boolean; late?: boolean; lost?: boolean } = {}) {
  const f = fakeGl([...ALL_EXTENSIONS, ...(o.clock ? [CLOCK] : [])]), said: string[] = []; let t = 0, left = o.asks ?? 5, open = 0;
  const own: Record<string, (...a: any[]) => unknown> = {
    beginQuery: () => { expect(open++).toBe(0); said.push('begin'); }, endQuery: () => { expect(--open).toBe(0); said.push('end'); }, fenceSync: () => { expect(open).toBe(0); said.push('fence'); return {}; }, flush: () => { said.push('flush'); }, clientWaitSync: () => { t += 2; return left-- > 0 ? 'later' : 'done'; }, isContextLost: () => !!o.lost, createQuery: () => ({}), deleteQuery: () => { said.push('forget'); }, deleteSync: () => { said.push('unfence'); },
    getQueryParameter: (_: unknown, what: unknown) => what === 'there' ? !o.late : 3e6, getParameter: () => !!o.disjoint, getExtension: (n: string) => (n === CLOCK && o.clock ? { TIME_ELAPSED_EXT: 'time', GPU_DISJOINT_EXT: 'torn' } : null),
  }, gl = new Proxy({ TIMEOUT_EXPIRED: 'later', QUERY_RESULT_AVAILABLE: 'there', QUERY_RESULT: 'ms' } as Record<string, unknown>, { get: (c, k: string) => c[k] ?? own[k] ?? (f.gl as any)[k] }) as unknown as WebGL2RenderingContext;
  const card = withGl(gl, () => t, { chew(n) { said.push(`chew ${n}`); t += 0.5; }, free() { said.push('free'); } }); return { card, said, tick: (ms: number) => { t += ms; }, wait: (ms: number) => { const until = t + ms, go = () => { t += 20; if (t < until) setTimeout(go); }; setTimeout(go); } };
}

describe('the card over WebGL', () => {
  it('is waited for behind a fence, and its time counts from the first call', async () => { const s = slow(), w = await ask(s.card, 7, 2, () => { s.said.push('picture'); s.tick(4); }); expect(s.said).toEqual(['chew 7', 'flush', 'picture', 'flush', 'picture', 'flush', 'fence', 'flush', 'unfence']); expect(w).toEqual({ told: 8, total: 0.5 + 8 + 12, card: null }); expect(s.card.clock).toBe(false); s.card.free(); expect(s.said.at(-1)).toBe('free'); });
  it('tells its own time for every picture alone, not for what it chews nor for the time between them', async () => { const s = slow({ clock: true }), w = await ask(s.card, 7, 2, () => { s.said.push('picture'); }); expect(s.said.filter(x => x !== 'flush').slice(0, 9)).toEqual(['chew 7', 'begin', 'picture', 'end', 'begin', 'picture', 'end', 'begin', 'end']); expect(w.card).toBe(9); expect(s.said.filter(x => x === 'forget').length).toBe(3); s.card.free(); });
  it('is not believed when something came between, and nobody waits for ever for its clock', async () => { const a = slow({ clock: true, disjoint: true }); expect((await ask(a.card, 0, 1, () => {})).card).toBeNull(); a.card.free(); const b = slow({ clock: true, late: true }), w = ask(b.card, 0, 1, () => {}); b.wait(600); expect((await w).card).toBeNull(); b.card.free(); });
  it('answers also when the context is lost in between', async () => { const s = slow({ clock: true, asks: 1e9, lost: true }); expect((await ask(s.card, 3, 1, () => {})).card).toBeNull(); s.card.free(); });
});

describe('the card over WebGPU', () => {
  function device(timestamps: boolean) {
    const said: string[] = [], marks: Record<number, bigint> = {}; let clock = 1000n;
    const g = { timestamps, queue: { submit() { said.push('submit'); }, onSubmittedWorkDone: async () => {} }, device: {
      createQuerySet: ({ count }: any) => ({ count, destroy() { said.push('no set'); } }), createBuffer: ({ size }: any) => ({ size, destroy() {}, mapAsync: async () => {}, unmap() {}, getMappedRange: (_: number, n: number) => BigUint64Array.from({ length: n / 8 }, (_, i) => marks[i] ?? 0n).buffer }),
      createCommandEncoder: () => ({ beginComputePass: ({ timestampWrites: w }: any) => { const i = w.beginningOfPassWriteIndex ?? w.endOfPassWriteIndex; said.push(`${w.beginningOfPassWriteIndex === undefined ? 'after' : 'before'} ${i}`); marks[i] = clock; return { end() {} }; }, resolveQuerySet: (_: unknown, from: number, n: number) => { said.push(`resolve ${from} ${n}`); }, copyBufferToBuffer() {}, finish: () => ({}) }) } } as unknown as Gpu;
    return { g, said, work: (ms: number) => { clock += BigInt(ms * 1e6); } };
  }
  it('writes the time down before and after every picture', async () => { const d = device(true), card = withGpu(d.g, () => 0, { chew() { d.said.push('chew'); d.work(50); }, free() {} }), w = await ask(card, 1, 2, () => { d.said.push('picture'); d.work(4); }); expect(card.clock).toBe(true); expect(d.said.filter(x => x !== 'submit')).toEqual(['chew', 'after 0', 'picture', 'before 1', 'after 2', 'picture', 'before 3', 'after 4', 'before 5', 'resolve 0 6']); expect(w.card).toBeCloseTo(8, 5); card.free(); expect(d.said).toContain('no set'); });
  it('does without where there is no clock', async () => { const d = device(false), card = withGpu(d.g, () => 0, { chew() {}, free() {} }); expect(await ask(card, 1, 1, () => {})).toEqual({ told: 0, total: 0, card: null }); expect(card.clock).toBe(false); expect(d.said).toEqual([]); });
});

it('the mill that a card gets to chew is one cheap call, and no layer of it can be left out', async () => {
  const f = fakeGl(), errors: string[] = [], g = createGl({ getContext: () => f.gl, addEventListener() { /* never lost */ } } as unknown as HTMLCanvasElement, m => errors.push(m))!, { readFileSync } = await import('node:fs'); await g.gl!.open(new Uint8Array(readFileSync(new URL('../../public/assets/gl/naga.wasm', import.meta.url))).buffer);
  const card = createCard(g); f.reset(); f.loud = true; const w = await ask(card, 40, 0, () => {}); expect(w.card).toBeNull(); expect(f.log.filter(([k]) => /^draw/.test(k)).map(([k, a]) => [k, a.slice(1)])).toEqual([['drawArraysInstanced', [0, 3, 40]]]); expect(f.log.some(([k, a]) => k === 'enable' && a[0] === f.gl.BLEND)).toBe(true); expect(errors).toEqual([]); card.free(); await g.gl!.settled(); expect(errors).toEqual([]);
});
