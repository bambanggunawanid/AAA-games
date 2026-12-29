/** The speed test: a calm line over the ride while it measures, and then one number, two sentences, and the text that can be sent. */
import './speed.css';
import { item, row, view, type View } from './controls.ts';
import { stepped, watch } from './diff.ts';
import { h, shown, text } from './dom.ts';
import { copyText } from './online.ts';
import type { UiActions, UiModel } from './types.ts';

/** For the settings, below what the picture is: where the test begins, and one line about it. */
export const speedRow = (act: UiActions): [HTMLDivElement, HTMLParagraphElement] => [
  row('field speedrow', h('span', { class: 'label' }, 'This device'), h('button', { type: 'button', class: 'quiet', click: () => act.speedTest(true) }, 'Speed test')),
  h('p', { class: 'about speedrow' }, 'Rides a piece of road for 25 seconds and finds out what this device can draw.', h('span', { class: 'sets' }, ' The picture is set to that.')),
];

/** Over the ride. What is missing from the picture is said, or it would look like a mistake. `update` answers whether the interface hides just now. */
export function speedRun(act: UiActions, root: HTMLElement): { el: HTMLElement; update(m: UiModel): boolean } {
  const says = h('p', { class: 'says', role: 'status' }), say = text(says), line = h('div', { class: 'way', role: 'progressbar', 'aria-label': 'Speed test', 'aria-valuemin': 0, 'aria-valuemax': 100 }, h('i')), size = stepped(500, v => `${v} 1`);
  const el = h('div', { class: 'speedrun', hidden: true }, says, line, h('button', { type: 'button', class: 'quiet', click: () => act.speedTest(false) }, 'Stop')), show = shown(el), bare = watch((on: boolean) => { root.style.display = on ? 'none' : ''; }), light = watch((on: boolean) => { root.toggleAttribute('data-light', on); });
  const move = watch((to: string) => { (line.firstElementChild as HTMLElement).style.scale = to; }), tell = watch((v: number) => { line.setAttribute('aria-valuenow', String(v)); });
  return { el, update({ screen, speed, lite }) {
    light(lite); const on = screen === 'ride' && !!speed; show(on); if (on) { say(speed.says); move(size(speed.at)); tell(Math.round(speed.at * 20) * 5); } bare(on && speed.bare); return on && speed.bare;
  } };
}

export function speedDone(act: UiActions): View {
  const title = h('h1'), setTitle = text(title), lines = h('div', { class: 'told' }), letter = h('pre'), setLetter = text(letter), close = () => act.speedTest(false); let words = '', later = 0;
  const send = item('Send', async () => {
    let done = ''; if (!await act.send(words)) { done = await copyText(words) ? 'Copied' : 'Copy it by hand'; if (done !== 'Copied') getSelection()?.selectAllChildren(letter); }
    if (done) { send.label(done); clearTimeout(later); later = window.setTimeout(() => send.label('Send'), 2600); }
  }, { kind: 'lead' });
  send.btn.setAttribute('aria-live', 'polite'); const fill = watch((l: readonly string[]) => { lines.replaceChildren(...l.map(t => h('p', { class: 'say' }, t))); });
  return {
    el: view('tested', h('header', null, title, lines), h('section', { class: 'letter' }, h('h2', null, 'This is what Send hands on'), h('div', { class: 'board' }, letter)), h('nav', { class: 'menu' }, send.el, item('Done', close, { back: true }).el)),
    back: close, first: () => send.el, entered() { letter.parentElement!.scrollTop = 0; },
    update({ speed }) { const d = speed?.done; if (!d) return; setTitle(d.title); fill(d.lines); setLetter(words = d.text); },
  };
}
