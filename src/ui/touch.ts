/** Two thumbs. The left one steers by dragging from wherever it lands, the right one presses the nearest of three rings
 *  and may roll from one to the next without lifting. */
import { h, shown } from './dom.ts';
import type { UiActions, UiModel } from './types.ts';

type Zone = 'tuck' | 'slide' | 'brake';
const ZONES: readonly Zone[] = ['tuck', 'slide', 'brake'];

export function createTouch(act: UiActions) {
  const knob = h('i'), line = h('span', { class: 'line' }, knob), steer = h('div', { class: 'steer' }, line);
  const rings = ZONES.map(z => h('span', { class: `ring ${z}` }, z[0].toUpperCase() + z.slice(1))), thumb = h('div', { class: 'thumb' }, ...rings);
  // UiActions has no "pause", so this presses the key the game already listens to
  const pause = h('button', { type: 'button', class: 'pause', 'aria-label': 'Pause', click: () => { for (const type of ['keydown', 'keyup']) document.body.dispatchEvent(new KeyboardEvent(type, { key: 'Escape', code: 'Escape', bubbles: true })); } }, h('i'));
  const tap = h('div', { class: 'tap' }), el = h('div', { class: 'touch' }, steer, thumb, pause);
  const visible = shown(el), tapVisible = shown(tap);

  const now = { steer: 0, tuck: false, brake: false, slide: false };
  const send = (s: number, tuck: boolean, brake: boolean, slide: boolean) => {
    if (s === now.steer && tuck === now.tuck && brake === now.brake && slide === now.slide) return;
    now.steer = s; now.tuck = tuck; now.brake = brake; now.slide = slide;
    act.touch({ ...now });
  };

  let left = -1, from = 0, reach = 60, tapped = false;
  const right = new Map<number, Zone>();
  const update = (s = now.steer) => {
    const on = (z: Zone) => { for (const v of right.values()) if (v === z) return true; return false; };
    ZONES.forEach((z, i) => rings[i].classList.toggle('on', on(z)));
    send(s, on('tuck'), on('brake'), on('slide') || tapped);
  };
  const release = () => { left = -1; tapped = false; right.clear(); line.classList.remove('on'); line.style.translate = knob.style.translate = ''; update(0); };

  function drag(e: PointerEvent): void {
    let d = e.clientX - from;
    // past the end of the line the start comes along, so turning back answers at once
    if (Math.abs(d) > reach) { from += d - Math.sign(d) * reach; d = Math.sign(d) * reach; line.style.translate = `${from}px ${line.dataset.y}px`; }
    knob.style.translate = `${d}px`;
    const v = Math.abs(d) / reach;
    update(v < .07 ? 0 : Math.sign(d) * Math.round((v - .07) / .93 * 50) / 50);
  }
  steer.addEventListener('pointerdown', e => {
    if (left >= 0) return;
    left = e.pointerId; steer.setPointerCapture(left);
    reach = line.clientWidth / 2; from = e.clientX; line.dataset.y = String(e.clientY);
    line.classList.add('on'); line.style.translate = `${from}px ${e.clientY}px`;
    drag(e);
  });
  steer.addEventListener('pointermove', e => { if (e.pointerId === left) drag(e); });
  const letGo = (e: PointerEvent) => { if (e.pointerId !== left) return; left = -1; line.classList.remove('on'); line.style.translate = knob.style.translate = ''; update(0); };
  steer.addEventListener('pointerup', letGo); steer.addEventListener('pointercancel', letGo);

  let centers: { x: number; y: number; r: number }[] = [];
  const nearest = (e: PointerEvent): Zone => {
    let best = 0, least = Infinity;
    centers.forEach((c, i) => { const d = Math.hypot(e.clientX - c.x, e.clientY - c.y) - c.r; if (d < least) { least = d; best = i; } });
    return ZONES[best];
  };
  thumb.addEventListener('pointerdown', e => {
    thumb.setPointerCapture(e.pointerId);
    centers = rings.map(r => { const b = r.getBoundingClientRect(); return { x: b.x + b.width / 2, y: b.y + b.height / 2, r: b.width / 2 }; });
    right.set(e.pointerId, nearest(e)); update();
  });
  thumb.addEventListener('pointermove', e => { const z = right.get(e.pointerId); if (z) { const n = nearest(e); if (n !== z) { right.set(e.pointerId, n); update(); } } });
  const lift = (e: PointerEvent) => { if (right.delete(e.pointerId)) update(); };
  thumb.addEventListener('pointerup', lift); thumb.addEventListener('pointercancel', lift);

  // lying on the road: a tap or click anywhere counts as the slide key, which gets the rider up again
  tap.addEventListener('pointerdown', e => { tap.setPointerCapture(e.pointerId); tapped = true; update(0); });
  for (const end of ['pointerup', 'pointercancel'] as const) tap.addEventListener(end, () => { tapped = false; update(0); });
  for (const e of [el, tap]) e.addEventListener('contextmenu', ev => ev.preventDefault());

  let live: string | null = null;
  return {
    el, tap,
    update(m: UiModel): void {
      const riding = m.screen === 'ride' && !m.paused, state = riding ? m.crash ? 'crash' : m.touch ? 'touch' : 'keys' : '';
      if (state === live) return;
      live = state;
      visible(state === 'touch' || state === 'crash' && m.touch); el.classList.toggle('idle', state === 'crash'); tapVisible(state === 'crash');
      release();
    },
  };
}
