/** Fingers on the glass: what steers, what presses, and what goes on after a fall. A few lines stand in for the browser; tools/app.mjs tries the same with real touches. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

/** As much of an element as src/ui/touch.ts and taps.ts ask for. Places are set by hand. */
class Thing extends EventTarget {
  kids: Thing[] = []; parent: Thing | null = null; names = new Set<string>(); attrs = new Map<string, string>(); style: Record<string, unknown> = { setProperty() {} }; dataset: Record<string, string> = {}; hidden = false; clientWidth = 120; box = [0, 0, 0, 0]; data = '';
  classList = { add: (n: string) => { this.names.add(n); }, remove: (n: string) => { this.names.delete(n); }, toggle: (n: string, on = !this.names.has(n)) => { if (on) this.names.add(n); else this.names.delete(n); return on; }, contains: (n: string) => this.names.has(n) };
  constructor(public tag = 'div') { super(); }
  get content() { const t = new Thing('svg'); return { firstElementChild: t }; }
  setAttribute(k: string, v: string) { if (k === 'class') for (const n of v.split(' ')) this.names.add(n); this.attrs.set(k, v); }
  append(...k: Thing[]) { for (const x of k) if (x instanceof Thing) { x.parent = this; this.kids.push(x); } } appendChild(k: Thing) { this.append(k); return k; }
  contains(o: unknown) { for (let x = o as Thing | null; x; x = x.parent) if (x === this) return true; return false; }
  closest(what: string) { const fits = (x: Thing) => what.split(', ').some(w => w === x.tag || (w === 'input[type=radio]' && x.tag === 'input' && x.attrs.get('type') === 'radio')); for (let x: Thing | null = this; x; x = x.parent) if (fits(x)) return x; return null; }
  querySelector() { return new Thing(); } setPointerCapture() {} click() { this.dispatchEvent(new Event('click')); }
  getBoundingClientRect() { const [x, y, w, h] = this.box; return { x, y, width: w, height: h, left: x, top: y, right: x + w, bottom: y + h }; }
  find(name: string): Thing { const all = (t: Thing): Thing[] => [t, ...t.kids.flatMap(all)]; return all(this).find(t => t.names.has(name))!; }
}
let page: EventTarget, off: AbortController;
beforeEach(() => {
  page = new EventTarget(); off = new AbortController(); vi.stubGlobal('Element', Thing);
  vi.stubGlobal('addEventListener', page.addEventListener.bind(page)); vi.stubGlobal('document', { createElement: (t: string) => new Thing(t), createTextNode: () => new Thing('#text'), elementFromPoint: (x: number, y: number) => under(x, y), body: new Thing('body') });
});
afterEach(() => { off.abort(); vi.unstubAllGlobals(); });
/** Whatever lies at this place, the topmost first. */
let there: Thing[] = []; const under = (x: number, y: number) => there.find(t => { const [l, o, w, h] = t.box; return x >= l && x <= l + w && y >= o && y <= o + h; }) ?? null;

describe('the thumbs', () => {
  const make = async () => {
    const { createTouch } = await import('../../src/ui/touch.ts'), said: any[] = [], t = createTouch({ touch: (c: any) => { said.push(c); }, lamp() {} } as any, off.signal), el = t.el as unknown as Thing, tap = t.tap as unknown as Thing;
    const places: Record<string, number[]> = { steer: [0, 0, 400, 360], thumb: [400, 0, 400, 360], tuck: [700, 170, 80, 80], slide: [690, 260, 90, 90], brake: [610, 280, 70, 70], skill: [620, 200, 70, 70], shove: [540, 280, 60, 60], fire: [540, 210, 60, 60] }; for (const [k, b] of Object.entries(places)) el.find(k).box = b;
    const model = (o: object = {}) => ({ screen: 'ride', paused: false, crash: null, touch: true, hud: { fight: { canSkill: true, canShove: true, ammo: 2, energy: 1, active: 0 }, lamp: null }, ...o }) as any;
    /** A finger event: it meets the page first and then the thing under it, as in a browser, where a finger belongs to what it has touched first. */
    const send = (type: string, id: number, x = 0, y = 0, at?: Thing) => { const e = Object.assign(new Event(type), { pointerId: id, clientX: x, clientY: y, pointerType: 'touch', isPrimary: id === 1 && type === 'pointerdown' }); page.dispatchEvent(e); at?.dispatchEvent(Object.assign(new Event(type), { pointerId: id, clientX: x, clientY: y })); };
    t.update(model()); return { t, model, send, steer: el.find('steer'), thumb: el.find('thumb'), tap, last: () => ({ ...said.at(-1) }) };
  };
  const none = { steer: 0, tuck: false, brake: false, slide: false, skill: false, shove: false, fire: false };

  it('steer, press and roll from one ring to the next, each finger for itself', async () => {
    const f = await make(); f.send('pointerdown', 1, 100, 250, f.steer); f.send('pointermove', 1, 130, 250); expect(f.last().steer).toBeCloseTo(0.46, 1);
    f.send('pointerdown', 2, 740, 210, f.thumb); expect(f.last()).toMatchObject({ tuck: true, slide: false }); f.send('pointermove', 2, 735, 305); expect(f.last()).toMatchObject({ tuck: false, slide: true }); expect(f.last().steer).toBeGreaterThan(0.4);
    f.send('pointerdown', 3, 655, 235, f.thumb); expect(f.last().skill).toBe(true); f.send('pointermove', 3, 740, 210); expect(f.last()).toMatchObject({ skill: true, tuck: false }); f.send('pointerup', 3); expect(f.last().skill).toBe(false);
    f.send('pointerup', 1); expect(f.last()).toMatchObject({ steer: 0, slide: true }); f.send('pointercancel', 2); expect(f.last()).toEqual(none);
  });
  it('go on after a fall without being lifted: the left one steers from where it lies, the right one does what it rests on', async () => {
    const f = await make(); f.send('pointerdown', 1, 100, 250, f.steer); f.send('pointermove', 1, 160, 250); f.send('pointerdown', 2, 740, 210, f.thumb); expect(f.last()).toMatchObject({ steer: 1, tuck: true });
    f.t.update(f.model({ crash: { title: '', hint: '' } })); expect(f.last()).toEqual(none); f.send('pointermove', 1, 170, 250); f.send('pointermove', 2, 735, 305); expect(f.last()).toEqual(none);          // lying there nothing steers
    f.send('pointerdown', 3, 500, 150, f.tap); expect(f.last().slide).toBe(true); f.t.update(f.model()); expect(f.last()).toMatchObject({ steer: 0, slide: true, tuck: false });
    f.send('pointermove', 1, 200, 250); expect(f.last().steer).toBeGreaterThan(0.4); f.send('pointerup', 3); expect(f.last().steer).toBeGreaterThan(0.4); expect(f.last().slide).toBe(true); f.send('pointerup', 2); expect(f.last().slide).toBe(false);
  });
  it('that has tapped to get the rider up may stay as well', async () => {
    const f = await make(); f.t.update(f.model({ crash: { title: '', hint: '' } })); f.send('pointerdown', 1, 90, 250, f.tap); f.t.update(f.model()); expect(f.last()).toEqual(none); f.send('pointermove', 1, 30, 250); expect(f.last().steer).toBe(-1); f.send('pointerup', 1); expect(f.last()).toEqual(none);
  });
  it('that rest on a skill or a rocket set nothing off by themselves', async () => {
    const f = await make(); f.send('pointerdown', 1, 570, 240, f.thumb); expect(f.last().fire).toBe(true); f.t.update(f.model({ paused: true })); expect(f.last()).toEqual(none); f.t.update(f.model()); expect(f.last()).toEqual(none); f.send('pointermove', 1, 740, 210); expect(f.last()).toEqual(none);
  });
  it('that nobody has seen leave do not block the next one', async () => {
    const f = await make(); f.send('pointerdown', 7, 100, 250, f.steer); f.send('pointermove', 7, 160, 250); expect(f.last().steer).toBe(1); f.send('pointerdown', 1, 200, 250, f.steer); expect(f.last().steer).toBe(0); f.send('pointermove', 1, 140, 250); expect(f.last().steer).toBe(-1);
  });
});

describe('a finger on a button', () => {
  const make = async () => {
    const { createTaps } = await import('../../src/ui/taps.ts'), layer = new Thing(), button = new Thing('button'), sign = new Thing('i'), radio = new Thing('input'), pressed: string[] = []; radio.setAttribute('type', 'radio'); layer.append(button, radio); button.append(sign); there = [sign, button, radio]; button.box = [100, 100, 60, 44]; sign.box = [120, 110, 10, 10]; radio.box = [200, 100, 50, 44];
    for (const [n, t] of [['button', button], ['radio', radio]] as const) t.addEventListener('click', () => { pressed.push(n); }); createTaps(layer as any, off.signal);
    /** `all`: fingers on the glass after this. Answers whether the browser may still make a click out of it. */
    const touch = (type: string, all: number, id: number, x: number, y: number, target: Thing, at: number, free = true) => { const e = new Event(type, { cancelable: free }); Object.defineProperties(e, { touches: { value: { length: all } }, changedTouches: { value: [{ identifier: id, clientX: x, clientY: y, target }] }, timeStamp: { value: at } }); page.dispatchEvent(e); return !e.defaultPrevented; };
    return { touch, button, sign, radio, pressed, rest: new Thing() };
  };
  it('alone and quick is left to the browser', async () => { const f = await make(); f.touch('touchstart', 1, 1, 125, 115, f.sign, 0); expect(f.touch('touchend', 0, 1, 126, 115, f.sign, 90)).toBe(true); expect(f.pressed).toEqual([]); });
  it('beside another finger presses, and the browser must not press once more', async () => {
    const f = await make(); f.touch('touchstart', 1, 1, 20, 300, f.rest, 0); f.touch('touchstart', 2, 2, 125, 115, f.sign, 500); expect(f.touch('touchend', 1, 2, 126, 115, f.sign, 580)).toBe(false); expect(f.pressed).toEqual(['button']);
    f.touch('touchstart', 2, 3, 210, 120, f.radio, 900); f.touch('touchend', 1, 3, 210, 120, f.radio, 960); expect(f.pressed).toEqual(['button', 'radio']);
    f.touch('touchend', 0, 1, 20, 300, f.rest, 2000); expect(f.pressed.length).toBe(2);
  });
  it('also presses when the other one came or went meanwhile', async () => { const f = await make(); f.touch('touchstart', 1, 1, 125, 115, f.sign, 0); f.touch('touchstart', 2, 2, 20, 300, f.rest, 40); f.touch('touchend', 1, 2, 20, 300, f.rest, 60); f.touch('touchend', 0, 1, 125, 115, f.sign, 90); expect(f.pressed).toEqual(['button']); });
  it('may take its time', async () => { const f = await make(); f.touch('touchstart', 1, 1, 125, 115, f.sign, 0); expect(f.touch('touchend', 0, 1, 125, 115, f.sign, 1500)).toBe(false); expect(f.pressed).toEqual(['button']); });
  it('that slides off, scrolls or belongs to something else presses nothing', async () => {
    const f = await make(); f.touch('touchstart', 1, 9, 20, 300, f.rest, 0);
    f.touch('touchstart', 2, 1, 125, 115, f.sign, 0); f.touch('touchend', 1, 1, 180, 115, f.sign, 90); f.touch('touchstart', 2, 1, 159, 115, f.button, 0); f.touch('touchend', 1, 1, 165, 115, f.button, 90); f.touch('touchstart', 2, 1, 125, 115, f.sign, 0); f.touch('touchend', 1, 1, 125, 118, f.sign, 90, false);
    const other = new Thing('button'); f.touch('touchstart', 2, 1, 125, 115, other, 0); f.touch('touchend', 1, 1, 125, 115, other, 90); expect(f.pressed).toEqual([]);
  });
});
