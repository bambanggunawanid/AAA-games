/** The few controls every menu is made of. Native inputs do the work and stay accessible, the drawing lies over them. */
import { flag, h, shown, text, type Kid } from './dom.ts';
import { watch } from './diff.ts';
import { hex } from './format.ts';
import { nearest, type Swatch } from './palette.ts';
import type { UiModel } from './types.ts';

export interface View {
  el: HTMLElement;
  update(m: UiModel): void;
  back?(): void;                              // Escape, gamepad B and the Back entry
  first?(): Element | null;                   // where the focus starts, otherwise the first row
  entered?(): void;                           // it has just come up
}

export const view = (name: string, ...kids: Kid[]) => h('section', { class: `view ${name}`, hidden: true, inert: true }, ...kids);
export const row = (kind: string, ...kids: Kid[]) => h('div', { class: `row ${kind}`, 'data-row': true }, ...kids);

/** One line of a menu: a word to press and, if there is something to say, a quiet note behind it. */
export function item(label: string, go: () => void, o: { kind?: string; back?: boolean; note?: string } = {}) {
  const btn = h('button', { type: 'button', class: 'item', 'data-back': o.back, click: () => go() }), note = h('span', { class: 'note' });
  const el = row(`entry ${o.kind ?? ''}`, btn, note);
  return { el, btn, label: text(btn, label), note: text(note, o.note), show: shown(el), off: watch((v: boolean) => { btn.disabled = v; }), mark: flag(el, 'marked') };
}

let count = 0;
interface Option<T> { value: T; name: string; face: Kid }

/** Radio buttons in one row. `mark` runs every frame, so a choice the game did not take falls back by itself. */
function radios<T>(kind: string, label: string, options: readonly Option<T>[], pick: (v: T) => void) {
  const name = `dk-${++count}`, id = `${name}-l`, said = h('span', { class: 'said' });
  const inputs = options.map(o => h('input', { type: 'radio', name, 'aria-label': o.name, change: () => pick(o.value) }));
  const el = row(`field ${kind}`, h('span', { class: 'label', id }, label),
    h('div', { class: 'set', role: 'radiogroup', 'aria-labelledby': id }, ...options.map((o, i) => h('label', { title: kind === 'choice' ? undefined : o.name }, inputs[i], o.face))), said);
  return { el, say: text(said), show: shown(el), mark: (i: number) => { if (i >= 0 && !inputs[i].checked) inputs[i].checked = true; } };
}

/** Words side by side, the chosen one is underlined. */
export function choice<T>(label: string, options: readonly (readonly [T, string])[], pick: (v: T) => void) {
  const r = radios('choice', label, options.map(([value, name]) => ({ value, name, face: h('span', null, name) })), pick);
  return { el: r.el, show: r.show, update: (v: T) => r.mark(options.findIndex(o => o[0] === v)) };
}

/** A small number: all of them side by side, or, where fingers need the room, only the chosen one between less and more (phone.css). */
export function amount(label: string, options: readonly number[], pick: (v: number) => void) {
  const r = radios('choice amount', label, options.map(value => ({ value, name: String(value), face: h('span', null, String(value)) })), pick), set = r.el.querySelector('.set')!; let at = 0;
  const step = (by: number, word: string, sign: string) => h('button', { type: 'button', class: 'step', 'aria-label': `${label}: ${word}`, click: () => { const v = options[at + by]; if (v !== undefined) pick(v); } }, sign), less = step(-1, 'one less', '\u2212'), more = step(1, 'one more', '+');
  set.prepend(less); set.append(more);
  return { el: r.el, show: r.show, update: (v: number) => { at = options.indexOf(v); r.mark(at); less.disabled = at <= 0; more.disabled = at === options.length - 1; } };
}

export function swatches(label: string, colors: readonly Swatch[], pick: (c: number) => void, kind = '') {
  const r = radios(`swatches ${kind}`, label, colors.map(s => ({ value: s.color, name: s.name, face: h('i', { style: `--c:${hex(s.color)}` }) })), pick);
  return { el: r.el, update: (c: number) => { const i = nearest(colors, c); r.mark(i); r.say(colors[i].name); } };
}

export function pictures(label: string, options: readonly { name: string; face: Kid }[], pick: (i: number) => void) {
  const r = radios('pictures', label, options.map((o, value) => ({ ...o, value })), pick);
  return { el: r.el, update: (i: number) => { r.mark(i); r.say(options[i]?.name ?? ''); } };
}

export function slider(label: string, o: { min: number; max: number; step: number; say: (v: number) => string }, set: (v: number) => void) {
  const said = h('span', { class: 'said' }), say = text(said);
  const input = h('input', { type: 'range', min: o.min, max: o.max, step: o.step, 'aria-label': label, input: () => { draw(input.valueAsNumber); set(input.valueAsNumber); } });
  const track = h('div', { class: 'track' }, input, h('i')), el = row('field slide', h('span', { class: 'label' }, label), track, said);
  const draw = watch((v: number) => {
    input.value = String(v); say(o.say(v)); input.setAttribute('aria-valuetext', o.say(v));
    track.style.setProperty('--v', String(Math.min(1, Math.max(0, (v - o.min) / (o.max - o.min)))));
  });
  return { el, update: draw };
}
/** 0..1 in the model, 0 to 100 on screen. */
export function percent(label: string, set: (v: number) => void) {
  const s = slider(label, { min: 0, max: 100, step: 5, say: v => v ? String(v) : 'Off' }, v => set(v / 100));
  return { el: s.el, update: (v: number) => s.update(Math.round(v * 100)) };
}

/** A line to write on. `done` runs on Enter. */
export function field(label: string, o: { max: number; hint?: string; clean: (t: string) => string; typed?: (t: string) => void; done?: () => void; kind?: string }, ...after: Kid[]) {
  const id = `dk-${++count}`, input = h('input', {
    type: 'text', id, maxlength: o.max, placeholder: o.hint, autocomplete: 'off', autocapitalize: o.kind === 'code' ? 'none' : 'words', spellcheck: 'false', enterkeyhint: o.done ? 'go' : 'done',
    input: () => {
      const t = o.clean(input.value);
      if (t !== input.value) { const at = Math.min(input.selectionStart ?? 99, t.length); input.value = t; input.setSelectionRange(at, at); }
      o.typed?.(t);
    },
  });
  const form = h('form', { class: 'write', submit: (e: SubmitEvent) => { e.preventDefault(); if (o.done) o.done(); else input.blur(); } }, input, ...after);
  const el = row(`field ${o.kind ?? ''}`, h('label', { class: 'label', for: id }, label), form);
  return { el, input, show: shown(el) };
}

/* ---------- help lines ---------- */

const ARROW = '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8.5 3L3.5 8l5 5M4 8h9"/></svg>';
const arrow = (dir: string) => { const k = h('kbd', { class: `arrow ${dir}`, 'aria-label': dir }); k.innerHTML = ARROW; return k; };
const SIGNS: Record<string, string> = { '\u2190': 'left', '\u2192': 'right', '\u2191': 'up', '\u2193': 'down' };
/** A sentence with arrow signs in it, the signs drawn like in the key help. The text face has no left and right arrow. */
export const drawn = (line: string): Kid[] => line.split(/([\u2190-\u2193])/).map(s => SIGNS[s] ? arrow(SIGNS[s]) : s);
export type Help = readonly (readonly [keys: string, what: string])[];
/** `[['left right', 'steer']]`: the four arrow words are drawn, everything else is set as it is. */
export const help = (kind: string, lines: Help) => h('ul', { class: `help ${kind}`, style: `--rows:${Math.ceil(lines.length / 2)}` }, ...lines.map(([keys, what]) =>
  h('li', null, h('span', { class: 'on' }, ...keys.split(' ').map(k => /^(left|right|up|down)$/.test(k) ? arrow(k) : h('kbd', null, k))), what)));

/** The keys of the ride. The interface shows them, the game listens to them. */
export const RIDE_KEYS: Help = [['left right', 'steer'], ['up', 'tuck'], ['down', 'brake'], ['Space', 'slide']];
/** E or K, Q or J, X or L: the second letter lies under the other hand. */
export const FIGHT_KEYS: Help = [['E', 'skill'], ['Q', 'shove'], ['X', 'rocket'], ['T', 'lamp at night']];
export const MORE_KEYS: Help = [['R', 'start over'], ['C', 'film a clip'], ['H', 'hide the numbers'], ['M', 'sound'], ['F', 'full screen'], ['Esc', 'pause']];
export const ONLINE_KEYS: Help = [['R', 'reset position'], ['1\u00a0to\u00a04', 'greet the others'], ...MORE_KEYS.slice(1)];
export const PAD_KEYS: Help = [['Stick', 'steer'], ['RT', 'tuck'], ['LT', 'brake'], ['A', 'slide'], ['B', 'skill'], ['X', 'shove'], ['LB', 'rocket'], ['R3', 'lamp at night'], ['Y', 'film a clip'], ['Start', 'pause']];
export const TOUCH_HELP = 'Left thumb steers. Right thumb tucks, slides and brakes.';
export const PAUSE_TOUCH_HELP = `${TOUCH_HELP} Beside them lie skill, shove and rocket, whenever there are any.`;
