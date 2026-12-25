/** What stands under a list that is longer than its place, and numbers that are set with less and more. tools/phone.mjs looks at both in every size of phone. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

/** Just enough of an element for h() and the controls. */
class Thing extends EventTarget {
  kids: Thing[] = []; names = new Set<string>(); attrs = new Map<string, string>(); style = { setProperty() {} }; hidden = false; disabled = false; checked = false; words = ''; after = (t: Thing) => { this.next = t; }; next: Thing | null = null;
  scrollHeight = 0; clientHeight = 0; scrollTop = 0; box = [0, 0]; inside: Thing[] = []; scrolled = 0;
  classList = { toggle: (n: string, on: boolean) => { if (on) this.names.add(n); else this.names.delete(n); } };
  constructor(public tag = 'div') { super(); }
  set data(v: string) { this.words = v; } get textContent(): string { return this.words + this.kids.map(k => k.textContent).join(''); } set innerHTML(_: string) { /* drawings */ }
  setAttribute(k: string, v: string) { this.attrs.set(k, v); if (k === 'class') for (const n of v.split(' ')) this.names.add(n); }
  append(...k: (Thing | string)[]) { for (const x of k) this.kids.push(typeof x === 'string' ? Object.assign(new Thing('#text'), { words: x }) : x); } prepend(...k: Thing[]) { this.kids.unshift(...k); } appendChild(k: Thing) { this.kids.push(k); return k; }
  querySelector(q: string): Thing { const all = (t: Thing): Thing[] => [t, ...t.kids.flatMap(all)]; return all(this).find(t => t.names.has(q.slice(1)))!; }
  querySelectorAll(q: string) { return this.inside.filter(t => q.split(', ').some(p => t.names.has(p.replace(/^.*[. ]/, '')) || p.endsWith(` ${t.tag}`) || p === t.tag)); }
  closest() { return null; } scrollBy(o: { top: number }) { this.scrolled += o.top; } getBoundingClientRect() { return { top: this.box[0], height: this.box[1], bottom: this.box[0] + this.box[1] }; }
}
beforeEach(() => { vi.stubGlobal('document', { createElement: (t: string) => new Thing(t), createTextNode: (w: string) => Object.assign(new Thing('#text'), { words: w }) }); });
afterEach(() => { vi.unstubAllGlobals(); });

describe('a list that goes on below its edge', () => {
  const make = async (names: string[]) => {
    const { goesOn } = await import('../../src/ui/more.ts'), list = new Thing(); list.box = [50, 200]; list.clientHeight = 200; list.scrollHeight = names.length * 46;
    const place = () => { list.inside = names.map((n, i) => Object.assign(new Thing('span'), { names: new Set(['label']), words: n, box: [50 + i * 46 - list.scrollTop, 46] })); }; place(); const look = goesOn(list as any), sign = list.next!;
    return { list, look, sign, place, said: () => (sign.hidden || sign.names.has('end') ? null : sign.textContent) };
  };
  it('names what is still to come, and nothing at its end', async () => {
    const l = await make(['Volume', 'Effects', 'Music', 'Vibration', 'Speed in', 'Steering help', 'Picture']); l.look(0); expect(l.said()).toBe('Speed in, Steering help, Picture');
    l.list.scrollTop = 60; l.place(); l.list.dispatchEvent(new Event('scroll')); expect(l.said()).toBe('Steering help, Picture'); l.list.scrollTop = 122; l.place(); l.list.dispatchEvent(new Event('scroll')); expect(l.said()).toBe(null); expect(l.sign.hidden).toBe(false);          // it keeps its place, so nothing jumps
    l.sign.dispatchEvent(new Event('click')); expect(l.list.scrolled).toBe(160);
  });
  it('says nothing where everything fits, and notices when that changes', async () => { const l = await make(['Name', 'Shirt']); l.look(0); expect(l.said()).toBe(null); expect(l.sign.hidden).toBe(true); l.list.scrollHeight = 400; l.list.inside.push(Object.assign(new Thing('span'), { names: new Set(['label']), words: 'Shoes', box: [300, 46] })); l.look(100); expect(l.said()).toBe(null); l.look(300); expect(l.said()).toBe('Shoes'); });
  it('counts people and rooms', async () => { const { stillToCome } = await import('../../src/ui/more.ts'); expect([stillToCome(4, []), stillToCome(10, ['Fastest on this coast']), stillToCome(0, ['Name', 'Shirt']), stillToCome(0, [])]).toEqual(['4 more', '10 more, Fastest on this coast', 'Name, Shirt', 'More']); });
});

it('a number is set with less and more, and never leaves its range', async () => {
  const { amount } = await import('../../src/ui/controls.ts'), said: number[] = [], a = amount('Aliens', [1, 2, 3, 4], n => { said.push(n); a.update(n); }), el = a.el as unknown as Thing, [less, ...rest] = el.querySelector('.set').kids, more = rest.at(-1)!; a.update(3); expect([less.attrs.get('aria-label'), more.attrs.get('aria-label')]).toEqual(['Aliens: one less', 'Aliens: one more']);
  const press = (b: Thing) => b.dispatchEvent(new Event('click')); press(more); expect([said, more.disabled, less.disabled]).toEqual([[4], true, false]); press(more); expect(said).toEqual([4]); press(less); press(less); press(less); press(less); expect(said).toEqual([4, 3, 2, 1]); expect([more.disabled, less.disabled]).toEqual([false, true]);
});
