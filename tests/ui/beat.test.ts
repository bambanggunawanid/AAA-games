/** What the interface asks of the browser during a ride: how often it changes the page, how often it draws, and that it never makes it lay out the page in the middle of a picture. A few lines stand in for the browser. */
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

/** What has happened to the page: changes that a browser has to lay out or paint, new places by `transform`, strokes on canvases, figures that were copied, and questions that force a layout. */
const told = { changes: 0, moves: 0, strokes: 0, copies: 0, asked: 0 }; let seen: (() => void)[] = [];
const style = () => new Proxy({ setProperty() { told.changes++; } } as Record<string, unknown>, { set(o, k: string, v) { if (o[k] !== v) { if (k === 'transform') told.moves++; else told.changes++; } o[k] = v; return true; } });
class Piece extends EventTarget {
  kids: Piece[] = []; names = new Set<string>(); style = style(); dataset: Record<string, string> = {}; width = 0; height = 0; clientWidth = 200; clientHeight = 180; isConnected = true; words = ''; #hidden = false; plays: { opacity: unknown; playState: string; cancel(): void; pause(): void; onfinish?: () => void }[] = [];
  classList = { toggle: (n: string, on = !this.names.has(n)) => { if (on !== this.names.has(n)) { told.changes++; if (on) this.names.add(n); else this.names.delete(n); } return on; } };
  constructor(public tag = 'div') { super(); }
  get content() { return { firstElementChild: new Piece('svg') }; } get children() { return this.kids; } get data() { return this.words; } set data(v: string) { told.changes++; this.words = v; } set textContent(v: string) { told.changes++; this.words = v; }
  get hidden() { return this.#hidden; } set hidden(v: boolean) { told.changes++; this.#hidden = v; }
  setAttribute(k: string, v: string) { if (k === 'class') for (const n of v.split(' ')) this.names.add(n); } toggleAttribute() { told.changes++; } remove() { told.changes++; }
  append(...k: Piece[]) { told.changes++; this.kids.push(...k); } prepend(...k: Piece[]) { this.append(...k); } replaceChildren(...k: Piece[]) { told.changes++; this.kids = k; } appendChild(k: Piece) { this.append(k); return k; } querySelector() { return new Piece('path'); }
  getBoundingClientRect() { told.asked++; return { x: 0, y: 0, width: 200, height: 40, top: 60, bottom: 100 }; } getAnimations() { told.asked++; return []; }
  animate(frames: unknown) { const p = { frames, opacity: 1, playState: 'running', cancel() { p.playState = 'idle'; }, pause() { p.playState = 'paused'; } }; this.plays.push(p as any); return p; }
  getContext() { const g: any = { canvas: this, measureText: () => ({ width: 10, fontBoundingBoxAscent: 14, fontBoundingBoxDescent: 4 }), createRadialGradient: () => ({ addColorStop() {} }), stroke: () => { told.strokes++; }, drawImage: () => { if (this.names.has('figures')) told.copies++; } }; return new Proxy(g, { get: (o, k) => (k in o ? o[k] : () => {}) }); }
}
const word = (w: string) => { const p = new Piece('#text'); p.words = w; return p; };
beforeEach(() => {
  seen = []; vi.stubGlobal('document', { createElement: (t: string) => new Piece(t), createTextNode: word, documentElement: new Piece('html'), fonts: { ready: new Promise(() => {}), check: () => true } });
  vi.stubGlobal('ResizeObserver', class { constructor(readonly say: (l: object[]) => void) {} observe(e: Piece) { seen.push(() => this.say([{ target: e, contentRect: { width: 800, height: 360 } }])); } disconnect() {} });
  vi.stubGlobal('getComputedStyle', () => { told.asked++; return { fontSize: '16px', lineHeight: '20px', letterSpacing: 'normal', fontWeight: '600', fontFamily: 'Barlow', color: 'rgb(255, 255, 255)', textShadow: 'rgba(0, 0, 0, 0.5) 0px 1px 2px', opacity: '1' }; });
  vi.stubGlobal('devicePixelRatio', 2); vi.stubGlobal('matchMedia', () => ({ matches: false }));
});
afterEach(() => { vi.unstubAllGlobals(); });

const ride = (): any => ({
  screen: 'ride', paused: false, crash: null, touch: true, drawn: true, settings: { units: 'mph', showStats: false }, stats: '',
  hud: { visible: true, speed: 14, clockMs: 72340, score: 4000, place: 2, of: 4, road: Float32Array.from({ length: 80 }, (_, i) => (i & 1 ? i * 2.7 : 0)), roadHeat: new Float32Array(40), progress: 0.2, others: [1, 2, 3, 4].map(i => ({ id: `r${i}`, name: `R${i}`, progress: 0.1 * i, color: i, self: i === 4 })), section: 'Gull bends', slide: 0, tuck: 0, draft: 0, hint: '', recording: false,
    tags: [{ id: 'r1', name: 'Mira', x: 300, y: 200, dist: 14, color: 1 }, { id: 'r2', name: 'Juno', x: 500, y: 180, dist: 30, color: 2 }], lamp: null,
    fight: { canSkill: true, canShove: true, energy: 0.2, skill: 'Second wind', active: 0, ammo: 3, drone: 0, fuel: 0.9, hurt: 0, lock: { x: 400, y: 200, hold: 0.1, name: 'Juno' }, foes: [{ id: 'a', name: 'Zix', hp: 3, max: 3, color: 5, ahead: true }], warn: false } },
});
/** One sixtieth of a second later everything has changed a little, as in a real ride. */
const on = (m: any, i: number) => { const h = m.hud; h.clockMs += 1000 / 60; h.speed += 0.06; h.score += 7; h.progress += 1e-4; for (const o of h.others) o.progress += 1e-3; for (const t of h.tags) t.x += 1; h.fight.energy += 1e-3; h.fight.fuel -= 1e-3; h.fight.lock.x += 1; for (let k = 0; k < 40; k++) h.road[k * 2] = 30 * Math.sin(i / 40) * (k / 40) ** 2; };

describe('the display of a ride', () => {
  const make = async () => { const { createHud } = await import('../../src/ui/hud.ts'), hud = createHud(), m = ride(), calm = { until: 0, bottom: 0, letters: 0 }; for (const f of seen) f(); let now = 1000; const picture = (i: number) => { on(m, i); now += 1000 / 60; hud.update(m, now, 'touch', calm); }; for (let i = 0; i < 30; i++) picture(i); return { m, picture, hud }; };
  it('changes with the tenths of the clock and leaves the page alone in between, while names and the mark follow in every picture', async () => {
    const { picture } = await make(); let busy = 0, moved = 0; for (let i = 30; i < 150; i++) { const { changes, copies, moves } = told; picture(i); if (told.changes > changes || told.copies > copies) busy++; if (told.moves - moves === 3) moved++; }
    expect(busy).toBeGreaterThanOrEqual(19); expect(busy).toBeLessThanOrEqual(21); expect(moved).toBe(120);
  });
  it('goes on when the clock stands still before the start', async () => { const { m, picture } = await make(); let busy = 0; for (let i = 0; i < 60; i++) { m.hud.clockMs = -3000 - 1000 / 60; const { changes, copies } = told; picture(i); if (told.changes > changes || told.copies > copies) busy++; } expect(busy).toBeGreaterThanOrEqual(6); expect(busy).toBeLessThanOrEqual(9); });
  it('draws the road ahead at most every eightieth of a second and not at all while it rests', async () => {
    const { m, picture } = await make(); told.strokes = told.copies = 0; for (let i = 30; i < 90; i++) picture(i); const runs = 6; expect(told.strokes).toBeGreaterThan(8 * runs); expect(told.strokes).toBeLessThanOrEqual(13 * runs);
    const still = m.hud.road.slice(); let last = 0; for (let i = 0; i < 240; i++) { const road = m.hud.road; picture(i); road.set(still); last = told.strokes; if (i === 180) told.strokes = 0; } expect(last).toBeLessThanOrEqual(13 * runs);
  });
  it('never makes the browser lay out the page', async () => { const { picture } = await make(); told.asked = 0; for (let i = 0; i < 60; i++) picture(i); expect(told.asked).toBe(0); });
});

describe('a message', () => {
  it('asks the page for nothing when it comes and when it has to go, and starts to fade from wherever it is', async () => {
    const { createMessages } = await import('../../src/ui/messages.ts'), s = createMessages(), m = ride(); s.update(m, 'touch'); told.asked = 0; seen = []; s.flash('First to the beach', '', { tone: 'good', ms: 2600 }); s.count(3); s.flash('Air', '+20'); expect(told.asked).toBe(0);
    expect(s.spot.letters).toBeGreaterThan(2); seen.at(-1)!(); expect(s.spot.bottom).toBe(100);                         // how far down it reaches is told when the page is laid out
    const flash = s.el.children[1] as unknown as Piece, before = flash.plays.length; expect(flash.names.has('flash')).toBe(true); told.asked = 0; s.update({ ...m, crash: { title: 'Down', hint: 'x' } }, 'touch'); expect(told.asked).toBe(0); expect(flash.plays.length).toBe(before + 1); expect(s.spot.until).toBe(0);
    const [old, out] = flash.plays.slice(-2) as any[]; expect(old.playState).toBe('running'); expect(out.frames).toEqual({ opacity: 0 }); out.onfinish(); expect([old.playState, out.playState]).toEqual(['idle', 'idle']);
  });
});

describe('what moves in every picture', () => {
  it('has an animation that stands still and adds nothing, and none where a browser cannot add', async () => {
    const { moves } = await import('../../src/ui/dom.ts'); for (const composite of ['add', undefined]) { const el = new Piece(), play = el.animate; el.animate = (f: unknown) => Object.assign(play.call(el, f), { effect: { composite } }); expect(moves(el as any)).toBe(el); expect(el.plays.map(p => p.playState)).toEqual([composite ? 'paused' : 'idle']); }
  });
});

describe('figures that are copied', () => {
  it('find every sign and every shadow of the style sheet', async () => {
    const { shadowsOf, sign, thousands } = await import('../../src/ui/figures.ts'); expect([...'0123456789:.,'].map(c => sign(c.charCodeAt(0)))).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]); expect([0, 999, 1000, 12045, 123456].map(thousands)).toEqual(['0', '999', '1,000', '12,045', '123,456']);
    expect(shadowsOf('rgba(20, 10, 4, 0.75) 0px 0px 1.5px, rgb(0 0 0 / .4) 0px 1px 3px')).toEqual([{ color: 'rgba(20, 10, 4, 0.75)', x: 0, y: 0, blur: 1.5 }, { color: 'rgb(0 0 0 / .4)', x: 0, y: 1, blur: 3 }]); expect(shadowsOf('none')).toEqual([]);
  });
});
