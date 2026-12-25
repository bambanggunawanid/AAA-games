/** Lists that go on below their lower edge. The fade there is easily taken for the end, so a line under the list names what is still to come, for example "Volume, Music, Vibration".
 *  A tap on it goes on by most of a page. */
import { drawn } from './controls.ts';
import { flag, h, shown, text } from './dom.ts';

/** Everything in the interface that may be longer than its place. */
export const LISTS = '.scroll, .roomlist, .riders, .board';
const NAMES = '.label, h2', ROWS = '.riders > li, .room, .order tr', FADE = 12, OFTEN = 250;          // px of the fade in which nothing can be read any more; ms between two looks

/** "4 more", "Name, Shirt, Pants", or both. */
export const stillToCome = (rows: number, names: readonly string[]): string => [...(rows ? [`${rows} more`] : []), ...names].join(', ') || 'More';

export function goesOn(list: HTMLElement): (now: number) => void {
  const words = h('span'), say = text(words), el = h('div', { class: 'more', 'aria-hidden': 'true', click: () => list.scrollBy({ top: list.clientHeight * .8, behavior: 'smooth' }) }, ...drawn('\u2193'), words), long = shown(el), end = flag(el, 'end'); let next = 0;
  const look = () => {
    const much = list.scrollHeight - list.clientHeight > 4; long(much); if (!much) return;
    const on = list.scrollHeight - list.clientHeight - list.scrollTop > 4; end(!on); if (!on) return;          // at the end it keeps its place, so that nothing jumps
    const edge = list.getBoundingClientRect().bottom - FADE, below = (e: Element) => { const b = e.getBoundingClientRect(); return b.height > 0 && b.top + b.height / 2 > edge; }, all = (what: string) => [...list.querySelectorAll(what)].filter(below);
    const names = all(NAMES), rows = all(ROWS).filter(r => !names.some(n => n.closest('.record')?.contains(r)));          // the heading of a table stands for its lines
    say(stillToCome(rows.length, names.map(e => e.textContent ?? '')));
  };
  list.after(el); list.addEventListener('scroll', look, { passive: true });
  return now => { if (now >= next) { next = now + OFTEN; look(); } };
}
