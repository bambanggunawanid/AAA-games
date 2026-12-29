/** The page's side of the Android app, with a stand-in for the phone. tools/app.mjs tries the same in a real browser. */
import { describe, expect, it, vi } from 'vitest';
import { createHost, edges, knock, type Phone } from '../../src/app/host.ts';

/** Just enough of a page. */
function page(view = 'title') {
  const said: string[] = [], pieces: Buffer[] = [], keys: string[] = [], style = new Map<string, string>();
  const phone: Phone = { version: () => '1.2.3 (45)', ready: () => { said.push('ready'); }, edges: () => '40.0,0.0,12.5,0.0', screen: n => { said.push(n); }, sound: on => { said.push(on ? 'music' : 'no music'); }, frames: n => { said.push(`aim ${n}`); }, buzz: (ms, s) => { said.push(`${ms} ms, ${s}`); }, share: t => { said.push(t); }, store: () => { said.push('store'); }, clipOpen: (n, t) => { said.push(`${n} ${t}`); return !n.startsWith('bad'); }, clipPart: b => { pieces.push(Buffer.from(b, 'base64')); return pieces.length < 6; }, clipDone: () => { queueMicrotask(() => at.dusklineClip(true)); } };
  const at: any = { DusklineApp: phone }, dk = { dataset: { view } };
  vi.stubGlobal('document', { documentElement: { style: { setProperty: (k: string, v: string) => { style.set(k, v); } } }, querySelector: () => dk, body: { dispatchEvent: (e: any) => { keys.push(`${e.type} ${e.key}`); } }, activeElement: null });
  vi.stubGlobal('KeyboardEvent', class { type: string; key: string; constructor(type: string, o: any) { this.type = type; this.key = o.key; } }); vi.stubGlobal('requestAnimationFrame', (f: () => void) => { f(); });
  vi.stubGlobal('FileReader', class { result = ''; onload = () => {}; readAsDataURL(b: Blob) { void b.arrayBuffer().then(a => { this.result = `data:video/mp4;base64,${Buffer.from(a).toString('base64')}`; this.onload(); }); } });
  return { at, said, pieces, keys, style, dk };
}
const model = (screen: string, paused = false, smooth = 60, music = 0, master = 0.8) => ({ screen, paused, settings: { smooth, music, master } }) as any;

describe('the app around the page', () => {
  it('is not there in a browser, and then nothing happens', async () => {
    const h = createHost({} as any); expect(h.app).toBe(false); h.watch(model('ride')); h.buzz(1, 1, 100); h.store(); expect((await h.save('a.mp4', new Blob(['x']))).ok).toBe(false);
  });
  it('hears once what is on the screen and what the player aims for', () => {
    const p = page(), h = createHost(p.at); expect(h.app).toBe(true); expect(h.version).toBe('1.2.3 (45)');
    for (const m of [model('loading'), model('loading'), model('title'), model('ride'), model('ride', true), model('ride', true), model('ride', false, 120), model('results', false, 120)]) h.watch(m);
    expect(p.said).toEqual(['loading', 'aim 60', 'ready', 'title', 'ride', 'paused', 'ride', 'aim 120', 'results']);
  });
  it('is asked for a faster screen when the game has use for one, and never against the player', () => {
    const p = page(), h = createHost(p.at), aims = () => p.said.splice(0).filter(s => /aim/.test(s)); h.watch(model('title')); expect(aims()).toEqual(['aim 60']); h.refresh(0); expect(aims()).toEqual([]); h.refresh(90); h.refresh(90); h.refresh(0); expect(aims()).toEqual(['aim 90']); h.watch(model('ride')); expect(aims()).toEqual([]);
    h.watch(model('ride', true, 30)); expect(aims()).toEqual(['aim 30']); h.refresh(120); expect(aims()).toEqual([]); h.watch(model('ride', true, 60)); expect(aims()).toEqual(['aim 120']); createHost({} as any).refresh(90);
    const q = page(), k = createHost(q.at); k.refresh(120); expect(q.said).toEqual([]); k.watch(model('title')); expect(q.said).toContain('aim 120');          // known from the last visit, before anything is on the screen
  });
  it('is asked for the speaker while the game has music of its own, and not longer', () => {
    const p = page(), h = createHost(p.at), tunes = () => p.said.splice(0).filter(s => /music/.test(s)); for (const s of ['loading', 'title', 'ride']) h.watch(model(s, false, 60, 0.5)); expect(tunes()).toEqual(['music']);
    h.watch(model('ride', false, 60, 0.5), true); expect(tunes()).toEqual(['no music']); h.watch(model('ride', false, 60, 0.5)); expect(tunes()).toEqual(['music']); h.watch(model('ride', false, 60, 0)); expect(tunes()).toEqual(['no music']); h.watch(model('ride', false, 60, 0.5, 0)); expect(tunes()).toEqual([]);
    const q = page('unsupported'), k = createHost(q.at); k.watch(model('unsupported', false, 60, 0.5)); expect(q.said).not.toContain('music');
  });
  it('says when others need the speaker: silent in a call, quieter for a few words, and then as before', () => {
    const p = page(), h = createHost(p.at), heard: [number, boolean][] = []; h.speaker((...a) => { heard.push(a); }); h.watch(model('ride', false, 60, 0.5)); p.said.length = 0;
    for (const k of [0, 0.25, 1]) p.at.dusklineSound(k); expect(heard).toEqual([[0, false], [0.25, false], [1, false]]); p.at.dusklineSound(0); h.watch(model('ride', true, 60, 0.5)); h.watch(model('ride', false, 60, 0.5)); expect(p.said).toEqual(['paused', 'ride']);          // nobody takes the speaker out of a call
  });
  it('leaves the speaker to other music that the player has started, until the ride goes on', () => {
    const p = page(), h = createHost(p.at), heard: [number, boolean][] = [], m = (paused: boolean, music = 0.5) => model('ride', paused, 60, music); h.speaker((...a) => { heard.push(a); }); h.watch(m(false)); p.said.length = 0;
    p.at.dusklineSound(-1); expect(heard).toEqual([[0, true]]); h.watch(m(true)); h.watch(m(true, 0.6)); expect(p.said).toEqual(['paused']); h.watch(m(false)); expect(p.said).toEqual(['paused', 'ride', 'music']); p.at.dusklineSound(1); h.watch(m(true)); h.watch(m(false)); expect(p.said.slice(3)).toEqual(['paused', 'ride']);
    // or the player turns the game's own music off: then both are heard
    p.said.length = 0; p.at.dusklineSound(-1); h.watch(m(true)); h.watch(m(true, 0)); p.at.dusklineSound(1); h.watch(m(false, 0)); expect(p.said).toEqual(['paused', 'no music', 'ride']); expect(heard.at(-1)).toEqual([1, false]);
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
  it('does not let a short knock cut off a longer one that is as hard', () => {
    let now = 1000; const clock = vi.spyOn(performance, 'now').mockImplementation(() => now), p = page(), h = createHost(p.at), felt = () => p.said.splice(0); h.buzz(1, 0.8, 420); h.buzz(1, 0.6, 130); expect(felt()).toEqual(['420 ms, 255']);          // the fall, and in the same moment the first blow of the body
    now += 200; h.buzz(0.4, 0, 90); expect(felt()).toEqual([]); h.buzz(0.4, 0, 400); expect(felt()).toEqual(['400 ms, 102']); now += 100; h.buzz(1, 0, 100); expect(felt()).toEqual(['100 ms, 255']); now += 101; h.buzz(0.1, 0, 50); expect(felt()).toEqual(['50 ms, 31']); clock.mockRestore();
  });
  it('hands a text to the share sheet of the phone, or to that of the browser, and says so where there is none', async () => {
    const p = page(); expect(await createHost(p.at).share('41 pictures a second')).toBe(true); expect(p.said).toContain('41 pictures a second'); expect(await createHost({} as any).share('x')).toBe(false); expect(await createHost({ navigator: {} } as any).share('x')).toBe(false);
    const given: string[] = [], browser = (name = '') => createHost({ navigator: { share: async (d: { text: string }) => { given.push(d.text); if (name) throw Object.assign(new Error(name), { name }); } } } as any); expect(await browser().share('a')).toBe(true); expect(await browser('AbortError').share('b')).toBe(true); expect(await browser('NotAllowedError').share('c')).toBe(false); expect(given).toEqual(['a', 'b', 'c']);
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
