/** A graphics card that goes away, and drivers that refuse the picture: what the page does then. */
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { createRescue, inShort } from '../../src/app/rescue.ts';
import { openStore } from '../../src/app/store.ts';
import { type Gpu, Unsupported } from '../../src/engine/gpu.ts';

const PHONE = 'Mozilla/5.0 (Linux; Android 14; K) Chrome/150.0.0.0 Mobile Safari/537.36', WEBGL = {} as NonNullable<Gpu['gl']>, settle = async () => { for (let i = 0; i < 20; i++) await Promise.resolve(); };
let kept: Record<string, string>, session: Record<string, string>, page: { hidden: boolean; listeners: (() => void)[] }, reloads: number;
const shelf = (of: () => Record<string, string>) => ({ getItem: (k: string) => of()[k] ?? null, setItem: (k: string, v: string) => { of()[k] = v; } });
beforeEach(() => {
  kept = {}; session = {}; reloads = 0; page = { hidden: false, listeners: [] }; vi.useFakeTimers(); vi.setSystemTime(1_800_000_000_000); vi.stubGlobal('window', globalThis); vi.stubGlobal('localStorage', shelf(() => kept)); vi.stubGlobal('sessionStorage', shelf(() => session));
  vi.stubGlobal('navigator', { userAgent: PHONE, language: 'en' }); vi.stubGlobal('location', { reload: () => { reloads++; } }); vi.stubGlobal('document', { get hidden() { return page.hidden; }, addEventListener: (_: string, f: () => void) => { page.listeners.push(f); } });
});
/** A page that has opened a card, as main.ts does it. */
function open(card: { gl?: Gpu['gl'] } | null, mobile = true) {
  let over = false, lose!: (reason: string) => void; const store = openStore(), said: string[] = [], lost = new Promise<GPUDeviceLostInfo>(ok => { lose = r => ok({ reason: r, message: '' } as unknown as GPUDeviceLostInfo); });
  const rescue = createRescue({ mobile, store, over: () => over, leave() { over = true; } }); if (card) rescue.watch({ ...card, lost }, () => { over = true; said.push('gone'); });
  return { rescue, store, said, get over() { return over; }, stop() { over = true; }, async lose(reason = 'unknown') { lose(reason); await settle(); } };
}
const remembered = () => { vi.runAllTimers(); return openStore().data.webgl; }, show = () => { page.hidden = false; for (const f of page.listeners.splice(0)) f(); };

describe('a phone that loses its card', () => {
  for (const reason of ['unknown', 'destroyed']) it(`starts again with WebGL if it was WebGPU, also when the browser calls that "${reason}"`, async () => {
    const a = open({}); expect(a.rescue.first).toBe(false); await a.lose(reason); expect([a.over, a.said, reloads]).toEqual([true, [], 0]); expect(remembered()).toBe(PHONE); expect(reloads).toBe(1);
    const b = open({ gl: WEBGL }); expect(b.rescue.first).toBe(true); expect(remembered()).toBe(PHONE); await b.lose(reason); expect(b.said).toEqual([]); vi.runAllTimers(); expect(reloads).toBe(2);             // the reload for WebGL was no reload of WebGL
    await open({ gl: WEBGL }).lose(reason).then(() => vi.runAllTimers()); expect(reloads).toBe(2); vi.setSystemTime(Date.now() + 61000); await open({ gl: WEBGL }).lose(reason); vi.runAllTimers(); expect(reloads).toBe(3);
  });
  it('says so when that happens over and over', async () => { for (const said of [[], [], ['gone'], ['gone']]) { const a = open({ gl: WEBGL }); if (said.length === 0 && reloads) vi.setSystemTime(Date.now() + 61000); await a.lose(); expect(a.said).toEqual(said); vi.runAllTimers(); } expect(reloads).toBe(2); });
  it('waits until somebody looks, and does not hold against WebGPU what happened in the background', async () => {
    page.hidden = true; const a = open({}); await a.lose('destroyed'); expect(remembered()).toBe(''); expect([a.over, a.said, reloads]).toEqual([true, [], 0]); show(); expect(reloads).toBe(1); expect(open({}).rescue.first).toBe(false);
  });
  it('leaves a message alone that is there already', async () => { const a = open({}); a.stop(); await a.lose(); expect([a.said, remembered(), reloads]).toEqual([[], '', 0]); });
  it('says so where nothing can be remembered, instead of starting again for ever', async () => { vi.stubGlobal('sessionStorage', { getItem() { throw new Error('closed'); }, setItem() { throw new Error('closed'); } }); const a = open({}); await a.lose(); expect(a.said).toEqual(['gone']); vi.runAllTimers(); expect(reloads).toBe(0); });
});
it('a computer never starts again by itself, and never changes the way of drawing', async () => { for (const reason of ['unknown', 'destroyed']) { const a = open({}, false); await a.lose(reason); expect([a.said, a.rescue.other(), remembered(), reloads]).toEqual([['gone'], false, '', 0]); } });

describe('a phone that has failed with WebGPU before', () => {
  beforeEach(() => { const { data, save } = openStore(); data.webgl = PHONE; save(); vi.runAllTimers(); });
  it('begins with WebGL until its browser is another one', () => { expect(open(null).rescue.first).toBe(true); expect(open(null, false).rescue.first).toBe(false); vi.stubGlobal('navigator', { userAgent: PHONE.replace('150', '151') }); expect(open({}).rescue.first).toBe(false); expect(remembered()).toBe(''); });
  it('knows a browser with a very long name again', async () => { const long = PHONE + ' app'.repeat(200); vi.stubGlobal('navigator', { userAgent: long }); await open({}).lose(); vi.runAllTimers(); expect(open(null).rescue.first).toBe(true); });
  it('forgets that when WebGL does not open and WebGPU does', () => { open({}); expect(remembered()).toBe(''); });
  it('forgets that when neither opens, so that everything gets another chance', async () => { const a = open(null); expect(await a.rescue.why(new Unsupported('adapter'))).toBe('nothing'); expect([remembered(), reloads]).toEqual(['', 0]); });
});

describe('loading that ends with an error', () => {
  const why = async (e: unknown, card: Parameters<typeof open>[0] = { gl: WEBGL }, mobile = true) => { const a = open(card, mobile), w = a.rescue.why(e); await vi.advanceTimersByTimeAsync(301); return [await w, a.over, remembered() !== '', reloads]; };
  it('knows the driver from the connection', async () => {
    for (const t of ["WebGL: terrain: ERROR: 0:211: 'this' : Illegal use of reserved word\n\nVertex shader is not compiled.", 'WebGL: the translator does not start: refused', 'no rgba32float in WebGL mode', 'shader objects: unknown name\n  4: let a = b;']) expect(await why(new Error(t)), t).toEqual(['driver', false, false, 0]);
    for (const e of [new Error('world/track.json: 404'), new Error('rider_a did not arrive'), new Error('gl/naga.wasm: this is another file'), new TypeError('Failed to fetch dynamically imported module: https://duskline.example/app/device-BD.js')]) expect(await why(e), e.message).toEqual(['files', false, false, 0]);
  });
  it('makes a phone start again with WebGL when WebGPU was at fault', async () => { expect(await why(new Error('shader objects: unknown name'), {})).toEqual(['driver', true, true, 1]); });
  it('gives WebGPU another chance when WebGL was only remembered, and only one', async () => {
    kept['duskline.1'] = JSON.stringify({ webgl: PHONE }); const no = new Error('WebGL: terrain: ERROR'); expect(await why(no)).toEqual(['driver', true, false, 1]); expect(open(null).rescue.first).toBe(false);
    expect(await why(no)).toEqual(['driver', false, false, 1]); kept['duskline.1'] = JSON.stringify({ webgl: PHONE }); expect(await why(no)).toEqual(['driver', false, false, 1]);
  });
  it('leaves a computer with a message', async () => { expect(await why(new TypeError("Failed to execute 'createTexture' on 'GPUDevice'"), {}, false)).toEqual(['driver', false, false, 0]); });
  it('waits for the word of a card that takes others with it', async () => {
    const a = open({}), ended = vi.fn(), w = a.rescue.why(new Error('A valid external Instance reference no longer exists.')).then(ended);
    await vi.advanceTimersByTimeAsync(100); expect([ended.mock.calls.length, a.over]).toEqual([0, false]); await a.lose('destroyed'); await w; expect([a.over, a.said, remembered(), reloads]).toEqual([true, [], PHONE, 1]);
  });
  it('is told in one short line', () => { expect(inShort(new Error("WebGL: terrain: ERROR: 0:211: 'this' : no\n\nVertex shader is not compiled."))).toBe("terrain: ERROR: 0:211: 'this' : no"); expect(inShort(new Error('x'.repeat(500)))).toHaveLength(140); expect(inShort('lost')).toBe('lost'); expect(inShort(undefined)).toBe('undefined'); });
});
