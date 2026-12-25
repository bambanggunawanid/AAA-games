/** The ride is made for a wide picture. A phone that is held upright in a browser gets a friendly sign, and whoever likes it upright may keep it so.
 *  The app for Android needs none: it always lies on its side. */
import { watch } from './diff.ts';
import { h, shown, svg } from './dom.ts';
import type { UiModel } from './types.ts';

const PHONE = '<svg class="phone" viewBox="-40 -40 80 80" aria-hidden="true"><g class="body"><rect x="-17" y="-31" width="34" height="62" rx="5.5"/><path class="sun" d="M-3 9.5a9.5 9.5 0 0 1 0-19z"/><path class="road" d="M.6-1.1L14-10V10L.6 1.1z"/></g></svg>';
/** Presses the key the game already listens to, as the pause button on the glass does. */
const pause = () => { for (const type of ['keydown', 'keyup']) document.body.dispatchEvent(new KeyboardEvent(type, { key: 'Escape', code: 'Escape', bubbles: true })); };

export function createTurn() {
  const upright = matchMedia('(orientation: portrait) and (pointer: coarse) and (max-width: 600px)'), way = screen.orientation as ScreenOrientation & { lock?(to: string): Promise<void> } | undefined; let kept = false;
  // many phones do not turn by themselves, because their owner has told them so: in full screen a page may ask for it
  const help = document.fullscreenEnabled && way?.lock ? h('button', { type: 'button', class: 'item', click: () => { void document.documentElement.requestFullscreen({ navigationUI: 'hide' }).then(() => way.lock!('landscape')).catch(() => {}); } }, 'Turn the picture') : null;
  const el = h('section', { class: 'turn', 'aria-label': 'Turn the phone', hidden: true }, svg(PHONE), h('h1', null, 'Turn the phone'), h('p', null, help ? 'The road needs a wide picture.' : 'The road needs a wide picture. If nothing turns, the rotation lock of the phone is on.'), help, h('button', { type: 'button', class: 'quiet', click: () => { kept = true; } }, 'Stay upright'));
  const show = shown(el), appears = watch((ride: boolean) => { if (ride) pause(); });
  return { el, update(m: UiModel): void { const on = upright.matches && !kept && !m.app && m.screen !== 'loading' && m.screen !== 'unsupported'; show(on); appears(on && m.screen === 'ride' && !m.paused); } };
}
