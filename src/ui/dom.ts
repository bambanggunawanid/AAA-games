import { watch } from './diff.ts';

export type Kid = Node | string | false | null | undefined;
type Props = Record<string, string | number | boolean | ((e: never) => void) | undefined>;

/** `h('button', { class: 'item', click: go }, 'Ride')`. Functions become listeners, false and undefined are left out. */
export function h<K extends keyof HTMLElementTagNameMap>(tag: K, props?: Props | null, ...kids: Kid[]): HTMLElementTagNameMap[K] {
  const el = document.createElement(tag);
  for (const k in props) {
    const v = props[k];
    if (typeof v === 'function') el.addEventListener(k, v as EventListener);
    else if (v !== undefined && v !== false) el.setAttribute(k, v === true ? '' : String(v));
  }
  for (const kid of kids) if (kid) el.append(kid);
  return el;
}

/** Only for the constant drawings in mark.ts. Names and other outside text go through text nodes. */
export function svg(markup: string): SVGSVGElement {
  const t = document.createElement('template');
  t.innerHTML = markup;
  return t.content.firstElementChild as SVGSVGElement;
}

/** A text node with a memory. */
export function text(el: HTMLElement, first = ''): (v: string) => boolean {
  const node = el.appendChild(document.createTextNode(first));
  return watch(v => { node.data = v; });
}
/** For what gets a new `transform` in every picture. A browser that finds one puts all surfaces of the page together anew, nearly a millisecond on a phone, unless an animation runs on that very element:
 *  then it only hands the new place on. So there is one that stands still and adds nothing. Older browsers cannot add: there it would take the place of the transform itself, so it goes again. */
export function moves<T extends Element>(el: T): T {
  const a = el.animate?.({ transform: ['translateX(0px)', 'translateX(0px)'] }, { duration: 1e9, composite: 'add' }); if ((a?.effect as KeyframeEffect | null)?.composite === 'add') a.pause(); else a?.cancel(); return el;
}
export const flag = (el: Element, name: string) => watch((on: boolean) => { el.classList.toggle(name, on); });
export const shown = (el: HTMLElement) => watch((on: boolean) => { el.hidden = !on; });
