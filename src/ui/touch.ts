/** Two thumbs. The left one steers by dragging from wherever it lands, the right one presses the nearest of three rings
 *  and may roll from one to the next without lifting. Skill, shove and rocket are smaller rings on the arc around them. */
import { h, shown, svg, text } from './dom.ts';
import { lampSign, rocketSign } from './faces.ts';
import { createRing } from './fight.ts';
import { meant, type Deed, type Spot, type Zone } from './thumbs.ts';
import type { UiActions, UiModel } from './types.ts';

const ZONES: readonly Zone[] = ['tuck', 'slide', 'brake'], DEEDS: readonly Deed[] = ['skill', 'shove', 'fire'];

export function createTouch(act: UiActions) {
  const knob = h('i'), line = h('span', { class: 'line' }, knob), steer = h('div', { class: 'steer' }, line);
  const rings = ZONES.map(z => h('span', { class: `ring ${z}` }, z[0].toUpperCase() + z.slice(1))), energy = createRing(h('b', null, 'Skill'));
  const shots = h('b'), rounds = text(shots), small = [h('span', { class: 'ring skill' }, energy.el), h('span', { class: 'ring shove' }, 'Shove'), h('span', { class: 'ring fire' }, svg(rocketSign), shots)], there = small.map(shown);
  const thumb = h('div', { class: 'thumb' }, ...rings, ...small);
  const lamp = h('button', { type: 'button', class: 'lampkey', 'aria-label': 'Head lamp', click: () => act.lamp() }, svg(lampSign)), hasLamp = shown(lamp);
  // UiActions has no "pause", so this presses the key the game already listens to
  const pause = h('button', { type: 'button', class: 'pause', 'aria-label': 'Pause', click: () => { for (const type of ['keydown', 'keyup']) document.body.dispatchEvent(new KeyboardEvent(type, { key: 'Escape', code: 'Escape', bubbles: true })); } }, h('i'));
  const tap = h('div', { class: 'tap' }), el = h('div', { class: 'touch' }, steer, thumb, pause, lamp);
  const visible = shown(el), tapVisible = shown(tap);

  const now = { steer: 0, tuck: false, brake: false, slide: false, skill: false, shove: false, fire: false };
  const send = (next: typeof now) => {
    if ((Object.keys(now) as (keyof typeof now)[]).every(k => next[k] === now[k])) return;
    Object.assign(now, next);
    act.touch({ ...now });
  };

  let left = -1, from = 0, reach = 60, tapped = false;
  const right = new Map<number, Zone | Deed>();
  const update = (s = now.steer) => {
    const on = (z: Zone | Deed) => { for (const v of right.values()) if (v === z) return true; return false; };
    ZONES.forEach((z, i) => rings[i].classList.toggle('on', on(z))); DEEDS.forEach((z, i) => small[i].classList.toggle('on', on(z)));
    send({ steer: s, tuck: on('tuck'), brake: on('brake'), slide: on('slide') || tapped, skill: on('skill'), shove: on('shove'), fire: on('fire') });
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

  let zones: Spot<Zone>[] = [], deeds: Spot<Deed>[] = [];
  const spot = <T>(el: HTMLElement, what: T): Spot<T> => { const b = el.getBoundingClientRect(); return { what, x: b.x + b.width / 2, y: b.y + b.height / 2, r: b.width / 2 }; };
  thumb.addEventListener('pointerdown', e => {
    thumb.setPointerCapture(e.pointerId);
    zones = rings.map((r, i) => spot(r, ZONES[i])); deeds = small.map((r, i) => spot(r, DEEDS[i])).filter(d => d.r > 0);
    right.set(e.pointerId, meant(e.clientX, e.clientY, zones, deeds)); update();
  });
  // rolling only leads along the riding buttons: a thumb on its way from tuck to slide must not fire anything
  thumb.addEventListener('pointermove', e => { const z = right.get(e.pointerId); if (z && (ZONES as readonly string[]).includes(z)) { const n = meant(e.clientX, e.clientY, zones, []); if (n !== z) { right.set(e.pointerId, n); update(); } } });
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
      if (state === 'touch') {
        const f = m.hud.fight;
        there[0](!!f && f.canSkill); there[1](!!f && f.canShove); there[2](!!f && f.ammo > 0); hasLamp(!!m.hud.lamp); lamp.classList.toggle('lit', !!m.hud.lamp?.on);
        if (f) { energy.update(f.energy, f.active); rounds(String(f.ammo)); }
      }
      if (state === live) return;
      live = state;
      visible(state === 'touch' || state === 'crash' && m.touch); el.classList.toggle('idle', state === 'crash'); tapVisible(state === 'crash');
      release();
    },
  };
}
