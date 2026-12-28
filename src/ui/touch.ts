/** Two thumbs. The left one steers by dragging from wherever it lands, the right one presses the nearest of three rings
 *  and may roll from one to the next without lifting. Skill, shove and rocket are smaller rings on the arc around them. */
import { h, moves, shown, svg, text } from './dom.ts';
import { lampSign, rocketSign } from './faces.ts';
import { createRing } from './fight.ts';
import { meant, type Deed, type Spot, type Zone } from './thumbs.ts';
import type { UiActions, UiModel } from './types.ts';

const ZONES: readonly Zone[] = ['tuck', 'slide', 'brake'], DEEDS: readonly Deed[] = ['skill', 'shove', 'fire'];

export function createTouch(act: UiActions, signal: AbortSignal) {
  const knob = moves(h('i')), line = moves(h('span', { class: 'line' }, knob)), steer = h('div', { class: 'steer' }, line);
  const rings = ZONES.map(z => h('span', { class: `ring ${z}` }, z[0].toUpperCase() + z.slice(1))), energy = createRing(h('b', null, 'Skill'));
  const shots = h('b'), rounds = text(shots), small = [h('span', { class: 'ring skill' }, energy.el), h('span', { class: 'ring shove' }, 'Shove'), h('span', { class: 'ring fire' }, svg(rocketSign), shots)], there = small.map(shown);
  const thumb = h('div', { class: 'thumb' }, h('div', { class: 'rings' }, ...rings, ...small));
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

  let left = -1, tapping = -1, from = 0, reach = 60, half = 0, knobAt = 0;
  const right = new Map<number, Zone | Deed>();
  /** Every finger on the picture and where it is. `left`: the half on which it came down; null for one that got the rider up again. */
  const fingers = new Map<number, { x: number; y: number; left: boolean | null }>();
  const update = (s = now.steer) => {
    const on = (z: Zone | Deed) => { for (const v of right.values()) if (v === z) return true; return false; };
    ZONES.forEach((z, i) => rings[i].classList.toggle('on', on(z))); DEEDS.forEach((z, i) => small[i].classList.toggle('on', on(z)));
    send({ steer: s, tuck: on('tuck'), brake: on('brake'), slide: on('slide') || tapping >= 0, skill: on('skill'), shove: on('shove'), fire: on('fire') });
  };
  const straight = () => { left = -1; line.classList.remove('on'); line.style.transform = knob.style.transform = ''; knobAt = 0; };
  const release = () => { straight(); tapping = -1; right.clear(); update(0); };

  function drag(x: number): void {
    let d = x - from;
    // past the end of the line the start comes along, so turning back answers at once
    if (Math.abs(d) > reach) { from += d - Math.sign(d) * reach; d = Math.sign(d) * reach; line.style.transform = `translate(${from}px, ${line.dataset.y}px)`; }
    const at = Math.round(d / 2) * 2; if (at !== knobAt) knob.style.transform = `translateX(${knobAt = at}px)`;          // it lies under the thumb: nobody misses a pixel, and most pictures leave it where it is
    const v = Math.abs(d) / reach;
    update(v < .07 ? 0 : Math.sign(d) * Math.round((v - .07) / .93 * 50) / 50);
  }
  /** From here on this finger steers, and where it lies now is the middle. */
  function hold(id: number, x: number, y: number): void {
    left = id; reach = line.clientWidth / 2; from = x; line.dataset.y = String(y);
    line.classList.add('on'); line.style.transform = `translate(${x}px, ${y}px)`;
    drag(x);
  }
  steer.addEventListener('pointerdown', e => { steer.setPointerCapture(e.pointerId); fingers.set(e.pointerId, { x: e.clientX, y: e.clientY, left: true }); if (left < 0) hold(e.pointerId, e.clientX, e.clientY); });

  let zones: Spot<Zone>[] = [], deeds: Spot<Deed>[] = []; const rides = (z: Zone | Deed): z is Zone => (ZONES as readonly string[]).includes(z);
  const spot = <T>(el: HTMLElement, what: T): Spot<T> => { const b = el.getBoundingClientRect(); return { what, x: b.x + b.width / 2, y: b.y + b.height / 2, r: b.width / 2 }; };
  const measure = () => { zones = rings.map((r, i) => spot(r, ZONES[i])); deeds = small.map((r, i) => spot(r, DEEDS[i])).filter(d => d.r > 0); half = thumb.getBoundingClientRect().x; };
  thumb.addEventListener('pointerdown', e => {
    thumb.setPointerCapture(e.pointerId); fingers.set(e.pointerId, { x: e.clientX, y: e.clientY, left: false });
    measure(); right.set(e.pointerId, meant(e.clientX, e.clientY, zones, deeds)); update();
  });

  // lying on the road: a tap or click anywhere counts as the slide key, which gets the rider up again
  tap.addEventListener('pointerdown', e => { tap.setPointerCapture(e.pointerId); fingers.set(e.pointerId, { x: e.clientX, y: e.clientY, left: null }); tapping = e.pointerId; update(0); });
  for (const e of [el, tap]) e.addEventListener('contextmenu', ev => ev.preventDefault());

  // a finger is followed wherever it goes, also over things that are hidden meanwhile
  const everywhere = { signal, capture: true, passive: true };
  addEventListener('pointerdown', e => { if (e.isPrimary && e.pointerType === 'touch' && fingers.size) { fingers.clear(); release(); } }, everywhere);          // the first finger on the glass: whatever was there before is gone, even if nobody has said so
  addEventListener('pointermove', e => {
    const id = e.pointerId, f = fingers.get(id), z = right.get(id); if (!f) return; f.x = e.clientX; f.y = e.clientY;
    if (id === left) drag(f.x);
    // rolling only leads along the riding buttons: a thumb on its way from tuck to slide must not fire anything
    else if (z && rides(z)) { const n = meant(f.x, f.y, zones, []); if (n !== z) { right.set(id, n); update(); } }
  }, everywhere);
  for (const end of ['pointerup', 'pointercancel'] as const) addEventListener(end, ({ pointerId: id }) => {
    if (!fingers.delete(id)) return; if (id === tapping) tapping = -1; right.delete(id);
    if (id === left) { straight(); update(0); } else update();
  }, everywhere);
  /** Nobody lifts the thumbs because the rider has fallen: those that still lie there go on from where they are. One that rests on a skill or a rocket has to press again. */
  function goOn(): void {
    if (!fingers.size) return; measure();
    for (const [id, f] of fingers) if (f.left ?? f.x < half) { if (left < 0) hold(id, f.x, f.y); } else { const z = meant(f.x, f.y, zones, deeds); if (rides(z)) right.set(id, z); }
    update();
  }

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
      release(); if (state === 'touch') goOn();
    },
  };
}
