/** The interface over the 3D picture. `render(model)` runs every frame, the views only touch what changed. */
import './ui.css';
import './phone.css';
import { flag, h } from './dom.ts';
import { createFocus } from './focus.ts';
import { createHud } from './hud.ts';
import { choose, loading, paused, settings, title, unsupported } from './menus.ts';
import { goesOn, LISTS } from './more.ts';
import { createMessages } from './messages.ts';
import { friends, lobby, nearby, results } from './online.ts';
import { rider } from './rider.ts';
import { speedDone, speedRun } from './speed.ts';
import { createTaps } from './taps.ts';
import { createTouch } from './touch.ts';
import { createTurn } from './turn.ts';
import type { View } from './controls.ts';
import type { CreateUi, Screen, UiModel } from './types.ts';

type Name = Screen | 'paused' | 'choose' | 'nearby';

export const createUi: CreateUi = (root, act) => {
  const layer = h('div', { class: 'dk' }), shade = h('div', { class: 'dk-shade' }), focus = createFocus(layer, act, by => { layer.dataset.input = by; });
  layer.dataset.input = focus.input();
  let inner = false;                            // settings opened from the pause: the app does not need to know
  let choosing = false;                         // what to ride is asked on top of the title: the app only hears the answer
  const views: Partial<Record<Name, View>> = {
    loading: loading(), unsupported: unsupported(), title: title(act, () => { choosing = true; }), choose: choose(act, () => { choosing = false; }), rider: rider(act), friends: friends(act), nearby: nearby(act), lobby: lobby(act), results: results(act),
    settings: settings(act, () => { if (inner) inner = false; else act.open('title'); }),
    paused: paused(act, () => { inner = true; }),
    speed: speedDone(act),
  };
  const off = new AbortController(), hud = createHud(), touch = createTouch(act, off.signal), messages = createMessages(), turn = createTurn(), thumbs = flag(layer, 'thumbs'), drawn = flag(layer, 'drawn');
  const lists = new Map(Object.values(views).map(v => [v, [...v.el.querySelectorAll<HTMLElement>(LISTS)].map(goesOn)]));
  // the messages lie under the numbers and names: the shade behind them must not dim those
  layer.append(messages.el, hud.el, touch.tap, touch.el, ...Object.values(views).map(v => v.el), turn.el);
  const speed = speedRun(act, root); layer.append(speed.el);
  root.append(layer, shade); createTaps(layer, off.signal);
  for (const font of ['400 1em "Young Serif"', '500 1em Barlow', '600 1em Barlow']) void document.fonts.load(font);

  let name: Name | null = null;
  const rows = new Map<Name, HTMLElement | null>();
  function show(next: Name, m: UiModel): void {
    const old = name && views[name], now = views[next];
    if (name) rows.set(name, focus.row());
    if (old) {
      old.el.inert = true; old.el.classList.add('off');
      setTimeout(() => { if (old.el.inert) { old.el.hidden = true; old.el.classList.remove('off'); } }, name === 'loading' ? 700 : 170);
    }
    // the wordmark writes itself once, when the picture first appears
    layer.classList.toggle('opening', next === 'title' && !rows.has('title'));
    name = next; layer.dataset.view = next;
    if (now) { now.el.classList.remove('off'); now.el.hidden = now.el.inert = false; now.update(m); now.entered?.(); }
    // coming back from a side view the focus is where it was, everywhere else it starts fresh
    const back = next === 'title' || next === 'paused' ? rows.get(next) : null;
    focus.enter(now?.el ?? null, now?.back && (() => now.back!()), back ?? now?.first?.(), next === 'results' ? 700 : 200);
  }

  return {
    render(m) {
      if (speed.update(m)) return;                // the speed test measures what is left without all of this
      const t = performance.now(), lying = m.screen === 'ride' && m.paused;
      if (!lying) inner = false;
      if (m.screen !== 'title') choosing = false;
      const want: Name = lying ? inner ? 'settings' : 'paused' : m.screen === 'title' && choosing ? 'choose' : m.screen === 'friends' && m.nearby ? 'nearby' : m.screen;
      if (want !== name) show(want, m);
      thumbs(m.touch); drawn(m.drawn);
      const now = views[want]; now?.update(m); if (now) for (const look of lists.get(now)!) look(t);
      hud.update(m, t, focus.input(), messages.spot);
      messages.update(m, focus.input());
      touch.update(m); turn.update(m);
      focus.poll(t);
    },
    flash: messages.flash, toast: messages.toast, count: messages.count,
    dispose() { off.abort(); focus.dispose(); hud.dispose(); layer.remove(); shade.remove(); },
  };
};
