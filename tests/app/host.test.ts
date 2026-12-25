/** The page's side of the Android app, with a stand-in for the phone. tools/app.mjs tries the same in a real browser. */
import { describe, expect, it, vi } from 'vitest';
import { createHost, edges, knock, type Phone } from '../../src/app/host.ts';

/** Just enough of a page. */
function page(view = 'title') {
  const said: string[] = [], pieces: Buffer[] = [], keys: string[] = [], style = new Map<string, string>();
  const phone: Phone = { version: () => '1.2.3 (45)', ready: () => { said.push('ready'); }, edges: () => '40.0,0.0,12.5,0.0', screen: n => { said.push(n); }, frames: n => { said.push(`aim ${n}`); }, buzz: (ms, s) => { said.push(`${ms} ms, ${s}`); }, share: t => { said.push(t); }, store: () => { said.push('store'); }, clipOpen: (n, t) => { said.push(`${n} ${t}`); return !n.startsWith('bad'); }, clipPart: b => { pieces.push(Buffer.from(b, 'base64')); return pieces.length < 6; }, clipDone: () => { queueMicrotask(() => at.dusklineClip(true)); } };
  const at: any = { DusklineApp: phone }, dk = { dataset: { view } };
  vi.stubGlobal('document', { documentElement: { style: { setProperty: (k: string, v: string) => { style.set(k, v); } } }, querySelector: () => dk, body: { dispatchEvent: (e: any) => { keys.push(`${e.type} ${e.key}`); } }, activeElement: null });
  vi.stubGlobal('KeyboardEvent', class { type: string; key: string; constructor(type: string, o: any) { this.type = type; this.key = o.key; } }); vi.stubGlobal('requestAnimationFrame', (f: () => void) => { f(); });
  vi.stubGlobal('FileReader', class { result = ''; onload = () => {}; readAsDataURL(b: Blob) { void b.arrayBuffer().then(a => { this.result = `data:video/mp4;base64,${Buffer.from(a).toString('base64')}`; this.onload(); }); } });
  return { at, said, pieces, keys, style, dk };
}
const model = (screen: string, paused = false, smooth = 60) => ({ screen, paused, settings: { smooth } }) as any;

describe('the app around the page', () => {
  it('is not there in a browser, and then nothing happens', async () => {
    const h = createHost({} as any); expect(h.app).toBe(false); h.watch(model('ride')); h.buzz(1, 1, 100); h.share('x'); h.store(); expect((await h.save('a.mp4', new Blob(['x']))).ok).toBe(false);
  });
  it('hears once what is on the screen and what the player aims for', () => {
    const p = page(), h = createHost(p.at); expect(h.app).toBe(true); expect(h.version).toBe('1.2.3 (45)');
    for (const m of [model('loading'), model('loading'), model('title'), model('ride'), model('ride', true), model('ride', true), model('ride', false, 120), model('results', false, 120)]) h.watch(m);
    expect(p.said).toEqual(['loading', 'aim 60', 'ready', 'title', 'ride', 'paused', 'ride', 'aim 120', 'results']);
  });
  it('tells how much the camera takes from the edges, now and later', () => {
    const p = page(); createHost(p.at); expect(Object.fromEntries(p.style)).toEqual({ '--cut-l': '40px', '--cut-t': '0px', '--cut-r': '12.5px', '--cut-b': '0px' }); p.at.dusklineEdges('0.0,0.0,40.0,0.0'); expect([p.style.get('--cut-l'), p.style.get('--cut-r')]).toEqual(['0px', '40px']);
    expect(edges('1,2,3')).toEqual([0, 0, 0, 0]); expect(edges('-5,x,9999,7')).toEqual([0, 0, 200, 7]);
  });
  it('sends its back button as Escape, but not where there is nothing to go back to', () => {
    for (const view of ['title', 'loading', 'unsupported']) { const p = page(view); createHost(p.at); expect(p.at.dusklineBack()).toBe(false); expect(p.keys).toEqual([]); }
    for (const view of ['choose', 'settings', 'ride', 'paused', 'lobby', 'results']) { const p = page(view); createHost(p.at); expect(p.at.dusklineBack()).toBe(true); expect(p.keys).toEqual(['keydown Escape', 'keyup Escape']); }
  });
  it('shakes as hard as a gamepad would, within what a hand likes', () => {
    expect(knock(1, 0.8, 420)).toEqual([420, 255]); expect(knock(0.1, 0.35, 90)).toEqual([90, 54]); expect(knock(0, 0, 0)).toEqual([10, 31]); expect(knock(9, 0, 5000)).toEqual([500, 255]);
  });
  it('takes a clip in pieces, whole and in order, one at a time', async () => {
    const p = page(), h = createHost(p.at), b = Uint8Array.from({ length: 1_000_003 }, (_, i) => i * 31 & 255), clip = new Blob([b], { type: 'video/mp4;codecs=avc1' }), one = h.save('duskline.mp4', clip), r = await one;
    expect(r).toEqual({ ok: true, text: 'Clip saved to the gallery' }); expect(p.pieces.length).toBe(3); expect(Buffer.concat(p.pieces).equals(Buffer.from(b))).toBe(true); expect(p.said).toContain('duskline.mp4 video/mp4');
  });
  it('says so when a clip finds no room', async () => {
    const p = page(), h = createHost(p.at); expect((await h.save('bad.mp4', new Blob(['x'], { type: 'video/mp4' }))).ok).toBe(false);
    expect(await h.save('long.mp4', new Blob([new Uint8Array(3e6)], { type: 'video/mp4' }))).toEqual({ ok: false, text: 'The clip was not saved' }); expect(p.pieces.length).toBe(6);
  });
});
