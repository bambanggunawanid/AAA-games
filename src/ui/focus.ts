/** Moves through the menus with keys, a gamepad or the mouse. Every line that can be used carries `data-row`:
 *  up and down go from row to row, left and right change what is in the row. */
import type { Input } from './format.ts';
import type { UiActions } from './types.ts';

type Dir = 'up' | 'down' | 'left' | 'right' | 'ok' | 'back';

const KEYS: Record<string, Dir> = {
  ArrowUp: 'up', ArrowDown: 'down', ArrowLeft: 'left', ArrowRight: 'right', KeyW: 'up', KeyS: 'down', KeyA: 'left', KeyD: 'right',
  Enter: 'ok', NumpadEnter: 'ok', Space: 'ok', Escape: 'back',
};
const USABLE = 'button:not(:disabled, .step), input:not(:disabled)';
const usable = (row: Element) => row.querySelector<HTMLElement>('input:checked:not(:disabled)') ?? row.querySelector<HTMLElement>(USABLE);
const isText = (el: unknown): el is HTMLInputElement => el instanceof HTMLInputElement && el.type === 'text';
const isRange = (el: unknown): el is HTMLInputElement => el instanceof HTMLInputElement && el.type === 'range';

export interface Focus {
  /** Makes `el` the only thing that listens. null while riding: then no key is touched.
   *  `calm` ms pass before confirm or back count, so a button pressed in the heat of the ride does not act here. */
  enter(el: HTMLElement | null, back?: () => void, first?: Element | null, calm?: number): void;
  /** The row that was used last in the current view. */
  row(): HTMLElement | null;
  poll(now: number): void;
  input(): Input;
  dispose(): void;
}

export function createFocus(layer: HTMLElement, act: Pick<UiActions, 'move' | 'confirm' | 'back'>, onInput: (by: Input) => void): Focus {
  let view: HTMLElement | null = null, goBack: (() => void) | undefined, row: HTMLElement | null = null;
  // some phones claim to have a mouse as well, because of their pen
  let by: Input = matchMedia('(any-pointer: fine)').matches && !/android|iphone|ipad/i.test(navigator.userAgent) ? 'keys' : 'touch', open = 0;
  const down = new Set<string>();                // keys pressed since the view opened: a key held from the ride must not act here
  const off = new AbortController(), on = { signal: off.signal }, first = { signal: off.signal, capture: true };

  const used = (now: Input) => { if (now !== by) onInput(by = now); };
  const rows = () => view ? [...view.querySelectorAll<HTMLElement>('[data-row]')].filter(r => r.getClientRects().length && !r.closest('[inert]') && usable(r)) : [];
  const focusRow = (r: HTMLElement | undefined) => {
    const el = r && usable(r);
    if (!el) return;
    el.focus({ preventScroll: true });
    r.scrollIntoView({ block: 'nearest' });
  };

  function press(dir: Dir): void {
    const at = document.activeElement, inside = view?.contains(at) ? at as HTMLElement : null;
    if (dir === 'back') { if (goBack) { act.back(); goBack(); } return; }
    if (dir === 'ok') {
      if (inside instanceof HTMLButtonElement) inside.click(); else if (!inside) focusRow(row ?? rows()[0]);
      return;
    }
    const all = rows(), here = inside && all.find(r => r.contains(inside));
    if (!here) { focusRow(row && all.includes(row) ? row : all[0]); return; }
    if (dir === 'up' || dir === 'down') {
      focusRow(all[(all.indexOf(here) + (dir === 'down' ? 1 : -1) + all.length) % all.length]);
      return act.move();
    }
    const step = dir === 'right' ? 1 : -1;
    if (isRange(inside)) {
      const was = inside.value;
      if (step > 0) inside.stepUp(); else inside.stepDown();
      if (inside.value !== was) { inside.dispatchEvent(new Event('input', { bubbles: true })); act.move(); }
      return;
    }
    const peers = [...here.querySelectorAll<HTMLElement>(USABLE)], next = peers[peers.indexOf(inside!) + step];
    if (!next) return;
    next.focus({ preventScroll: true });
    if (next instanceof HTMLInputElement && next.type === 'radio') { next.checked = true; next.dispatchEvent(new Event('change', { bubbles: true })); }
    act.move();
  }

  addEventListener('keydown', e => {
    if (!view && e.isTrusted) used('keys');       // the hints of the ride name the keys of whatever is in use
    if (!view || e.isComposing) return;
    const dir = KEYS[e.code], typing = isText(e.target);
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    // letters typed into a field belong to the field, the game must not take an M for "mute"
    if (typing && !(dir && /^Arrow(Up|Down)$|^Escape$/.test(e.code))) { e.stopImmediatePropagation(); return; }
    if (!dir) return;
    e.preventDefault(); e.stopImmediatePropagation();
    if (!e.repeat) down.add(e.code); else if (!down.has(e.code) || dir === 'ok' || dir === 'back') return;
    if ((dir === 'ok' || dir === 'back') && performance.now() < open) return;
    if (e.isTrusted) used('keys');                // the back button of a phone sends Escape by script
    press(dir);
  }, first);
  // Firefox presses a button when Space is released, even though the key press was already used
  addEventListener('keyup', e => { if (view && e.code === 'Space' && e.target instanceof HTMLButtonElement) e.preventDefault(); }, first);

  layer.addEventListener('focusin', e => {
    row = (e.target as HTMLElement).closest('[data-row]');
    if (isText(e.target) && by !== 'touch') e.target.select();
  }, on);
  layer.addEventListener('click', e => {
    const b = (e.target as HTMLElement).closest('button');
    if (b && view?.contains(b)) if (b.hasAttribute('data-back')) act.back(); else act.confirm();
  }, first);
  layer.addEventListener('change', e => { if (e.isTrusted && !isText(e.target)) act.move(); }, on);
  // the pointer picks a row just by passing over it, like the arrow keys do
  layer.addEventListener('pointermove', e => {
    if (e.pointerType !== 'mouse' || !view || (!e.movementX && !e.movementY)) return;
    used('mouse');
    const r = (e.target as HTMLElement).closest<HTMLElement>('[data-row]');
    if (!r || r === row && r.contains(document.activeElement) || isText(document.activeElement) || e.buttons) return;
    const el = usable(r);
    if (el && !isText(el)) { el.focus({ preventScroll: true }); act.move(); }
  }, on);
  addEventListener('pointerdown', e => used(e.pointerType === 'mouse' ? 'mouse' : 'touch'), first);

  /* gamepad: only read while a menu is open and a pad is there. Start stays with the game, which reads it as "pause" */
  let pads = 0, held: Dir | null = null, ready = false, again = 0;
  addEventListener('gamepadconnected', () => { pads++; }, on);
  addEventListener('gamepaddisconnected', () => { pads = Math.max(0, pads - 1); }, on);
  function read(): Dir | null {
    for (const p of navigator.getGamepads()) {
      if (!p?.connected) continue;
      const b = p.buttons, x = p.axes[0] ?? 0, y = p.axes[1] ?? 0;
      if (b[0]?.pressed) return 'ok';
      if (b[1]?.pressed) return 'back';
      if (b[12]?.pressed || y < -.6) return 'up';
      if (b[13]?.pressed || y > .6) return 'down';
      if (b[14]?.pressed || x < -.6) return 'left';
      if (b[15]?.pressed || x > .6) return 'right';
    }
    return null;
  }

  function busy(): boolean {
    for (const p of navigator.getGamepads()) if (p?.connected && (Math.abs(p.axes[0] ?? 0) > .4 || p.buttons.some(b => b.pressed))) return true;
    return false;
  }

  return {
    enter(el, back, start, calm = 200) {
      if (view?.contains(document.activeElement)) (document.activeElement as HTMLElement).blur();
      view = el; goBack = back; row = null; ready = false; open = performance.now() + calm; down.clear();
      if (!el) return;
      row = start?.closest<HTMLElement>('[data-row]') ?? (by === 'touch' ? null : rows()[0]) ?? null;          // to find the first row the page has to be laid out, and a finger needs none
      if (by !== 'touch' && row) focusRow(row);
    },
    row: () => row,
    poll(now) {
      if (!pads) return;
      if (!view) { if (by !== 'pad' && busy()) used('pad'); return; }
      const dir = read();
      if (!dir) { held = null; ready = true; return; }
      if (!ready) return;
      const once = dir === 'ok' || dir === 'back';
      if (dir === held && (once || now < again) || once && now < open) return;
      again = now + (dir === held ? 110 : 380); held = dir;
      used('pad');
      press(dir);
    },
    input: () => by,
    dispose() { off.abort(); view = null; },
  };
}
