/** Numbers that change many times a second, and the riders on the line of the course. As text and boxes every change is laid out, painted with soft shadows and rasterised by the very chip that
 *  draws the ride. Here each figure and each dot is painted once, just as the style sheet has it, and from then on only copied.
 *  The text is there as well, unseen, with a nought for every figure: it holds the place and throws the wide shadow, and it changes only when a figure comes or goes. */
import { h, text } from './dom.ts';
import { hex } from './format.ts';

const SIGNS = '0123456789:.,', FIGURES = 10, REACH = 1.3;           // a shadow is gone at 1.3 times its blur
/** Where a sign stands in the sheet, by its character code. */
export const sign = (code: number): number => (code >= 48 && code <= 58 ? code - 48 : code === 46 ? 11 : 12);
/** `12,480`. */
export const thousands = (n: number): string => (n < 1000 ? String(n) : `${Math.floor(n / 1000)},${String(n % 1000).padStart(3, '0')}`);

export interface Shadow { color: string; x: number; y: number; blur: number }
/** The shadows of a computed style, the topmost first. */
export function shadowsOf(css: string): Shadow[] {
  return [...css.matchAll(/([a-z-]+\([^)]*\)|#[\da-f]+)\s+(-?[\d.]+)px\s+(-?[\d.]+)px\s+([\d.]+)px/gi)].map(([, color, x, y, blur]) => ({ color, x: Number(x), y: Number(y), blur: Number(blur) }));
}

/** All signs of one font, size and colour side by side: above only their shadows, below them the signs themselves, because the shadow of one must not fall on its neighbour. In pixels of the screen.
 *  A sign stands `room` pixels inside its cell and is drawn from `top` on, `tall` high. */
interface Sheet { picture: HTMLCanvasElement; cell: number; step: number[]; room: number; high: number; top: number; tall: number }
const sheets = new Map<string, Sheet>();
/** Paints a sheet with the help of `g`, whose canvas stands where the figures will: only there it knows the style, figures of equal width included. */
function sheetOf(g: CanvasRenderingContext2D, s: CSSStyleDeclaration, k: number): Sheet {
  const font = `${s.fontWeight} ${parseFloat(s.fontSize) * k}px ${s.fontFamily}`, key = [font, s.color, s.textShadow, s.lineHeight, s.letterSpacing, document.fonts.check(font, SIGNS)].join('|'), known = sheets.get(key); if (known) return known;
  const size = parseFloat(s.fontSize) * k, line = parseFloat(s.lineHeight) * k || size * 1.2, gap = parseFloat(s.letterSpacing) * k || 0, shadows = shadowsOf(s.textShadow).map(q => ({ ...q, x: q.x * k, y: q.y * k, blur: q.blur * k })).reverse(), room = Math.ceil(Math.max(3, ...shadows.map(q => q.blur * REACH + Math.max(Math.abs(q.x), Math.abs(q.y)))));
  g.font = font; const m = g.measureText('0'), up = Math.round(m.fontBoundingBoxAscent ?? size), down = Math.round(m.fontBoundingBoxDescent ?? size * .2), widths = [...SIGNS].map(c => g.measureText(c).width), widest = Math.max(...widths.slice(0, FIGURES)), cell = Math.ceil(widest) + 2 * room, high = Math.round(line) + 2 * room, base = room + Math.round((line - up - down) / 2) + up;
  const picture = document.createElement('canvas'), to = picture.getContext('2d')!, c = g.canvas, AWAY = cell * 4; picture.width = cell * SIGNS.length; picture.height = high * 2; c.width = cell; c.height = high;
  [...SIGNS].forEach((t, i) => {
    const x = room + (i < FIGURES ? Math.round((widest - widths[i]) / 2) : 0);      // where a browser only has figures of different width, each stands in the middle of its place
    g.font = font; g.fillStyle = '#000'; for (const q of shadows) { g.shadowColor = q.color; g.shadowBlur = q.blur; g.shadowOffsetX = AWAY + q.x; g.shadowOffsetY = q.y; g.fillText(t, x - AWAY, base); }          // the sign itself stays outside
    to.drawImage(c, i * cell, 0); g.shadowColor = 'transparent'; g.clearRect(0, 0, cell, high); g.fillStyle = s.color; g.fillText(t, x, base); to.drawImage(c, i * cell, high); g.clearRect(0, 0, cell, high);
  });
  const top = Math.max(0, base - Math.ceil(size * .8)), o = { picture, cell, step: widths.map((w, i) => (i < FIGURES ? widest : w) + gap), room, high, top, tall: Math.min(high, base + Math.ceil(size * .2)) - top }; sheets.set(key, o); return o;
}

/** Calls `fit` whenever the place has another size or the letters have arrived. */
function fitting(place: Element, fit: () => void): () => void {
  let gone = false; const size = new ResizeObserver(() => fit()); size.observe(place); void document.fonts?.ready.then(() => { if (!gone) fit(); }); return () => { gone = true; size.disconnect(); };
}
const fineness = () => Math.min(3, devicePixelRatio || 1);

/** A number in `place`, whose style says how it looks and to which side it is set. */
export function figures(place: HTMLElement): { set(t: string): void; dispose(): void } {
  const hold = h('span', { class: 'hold' }), holds = text(hold), el = h('canvas', { class: 'figures' }), g = el.getContext('2d')!; place.append(hold, el);
  let sheet: Sheet | null = null, last = '', shape = '', k = 1;
  /** Draws everything from sign `from` on. What stands before it is only touched where the shadow of `from` lies on it. */
  const draw = (from: number) => {
    const s = sheet!, n = last.length; let wide = 0, left = 0; for (let i = 0; i < n; i++) { if (i === from) left = Math.round(wide); wide += s.step[sign(last.charCodeAt(i))]; } const w = Math.round(wide) + 2 * s.room;
    if (w !== el.width || s.high !== el.height) { el.width = w; el.height = s.high; el.style.cssText = `width: ${w / k}px; height: ${s.high / k}px; margin: ${-s.room / k}px`; left = 0; }
    g.save(); g.beginPath(); g.rect(left, 0, w - left, s.high); g.clip(); g.clearRect(left, 0, w - left, s.high);
    for (let row = 0; row < 2; row++) for (let i = 0, x = 0; i < n; i++) {
      const c = sign(last.charCodeAt(i)), X = Math.round(x); x += s.step[c]; if (X + s.cell <= left) continue;
      if (row) g.drawImage(s.picture, c * s.cell + s.room - 2, s.high + s.top, s.cell - 2 * s.room + 4, s.tall, X + s.room - 2, s.top, s.cell - 2 * s.room + 4, s.tall); else g.drawImage(s.picture, c * s.cell, 0, s.cell, s.high, X, 0, s.cell, s.high);
    } g.restore();
  };
  const off = fitting(place, () => { if (!place.isConnected) return; k = fineness(); sheet = sheetOf(g, getComputedStyle(el), k); el.width = 0; if (last) draw(0); });
  return {
    set(t) {
      if (t === last) return; const was = last, now = t.replace(/\d/g, '0'); let from = 0; if (now === shape) while (t[from] === was[from]) from++; else holds(shape = now);
      last = t; if (sheet) draw(from);
    }, dispose: off };
}

const DARK = 'rgb(22 13 7 / .8)', RING = 'rgb(255 255 255 / .9)', OWN = '#ffd23f';
/** Everybody on the line of the course. A dot moves on once it has got half a pixel further. */
export function createDots(line: HTMLElement): { draw(all: readonly { progress: number; color: number; self: boolean }[]): void; dispose(): void } {
  const el = h('canvas', { class: 'dots' }), g = el.getContext('2d')!, beads = new Map<number, HTMLCanvasElement>(); line.append(el);
  let rem = 16, k = 1, wide = 0, room = 0, now = new Int32Array(32), was = new Int32Array(32), n = -1;
  /** One rider: the colour, a white ring and a shadow around it. */
  const bead = (color: number, self: boolean): HTMLCanvasElement => {
    const key = self ? -1 : color; let c = beads.get(key); if (c) return c; c = document.createElement('canvas'); c.width = c.height = 2 * room; const b = c.getContext('2d')!, r = (self ? .42 : .28) * rem * k, disc = (r: number, fill: string) => { b.fillStyle = fill; b.beginPath(); b.arc(room, room, r, 0, 7); b.fill(); };
    b.shadowColor = DARK; b.shadowBlur = .3 * rem * k; disc(r, '#000'); b.shadowColor = 'transparent'; b.globalCompositeOperation = 'destination-out'; disc(r, '#000'); b.globalCompositeOperation = 'source-over'; b.beginPath(); b.fillStyle = RING; b.arc(room, room, r + .09 * rem * k, 0, 7); b.arc(room, room, r, 0, 7, true); b.fill(); disc(r, self ? OWN : hex(color)); beads.set(key, c); return c;
  };
  const off = fitting(line, () => {
    k = fineness(); rem = parseFloat(getComputedStyle(document.documentElement).fontSize) || 16; wide = line.clientWidth * k; room = Math.ceil((.42 + .09 + .3 * REACH) * rem * k); beads.clear(); n = -1; if (!wide) return;
    el.width = Math.round(wide) + 2 * room; el.height = 2 * room; el.style.cssText = `width: ${el.width / k}px; height: ${el.height / k}px; margin: ${-room / k}px`;
  });
  return {
    draw(all) {
      if (!wide) return; if (now.length < all.length * 2) { now = new Int32Array(all.length * 4); was = new Int32Array(all.length * 4); n = -1; }
      let same = n === all.length; for (let i = 0; i < all.length; i++) { const x = Math.round(Math.min(1, Math.max(0, all[i].progress)) * wide), c = all[i].self ? -1 : all[i].color; if (was[i * 2] !== x || was[i * 2 + 1] !== c) same = false; now[i * 2] = x; now[i * 2 + 1] = c; }
      if (same) return; const old = was; was = now; now = old; n = all.length; g.clearRect(0, 0, el.width, el.height);
      for (let own = 0; own < 2; own++) for (let i = 0; i < n; i++) if (+all[i].self === own) g.drawImage(bead(all[i].color, all[i].self), was[i * 2], 0);
    },
    dispose: off,
  };
}
