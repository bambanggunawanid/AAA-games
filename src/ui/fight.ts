/** What a ride with skills and foes adds to the numbers: the ring of energy, rockets, drone, jets, the mark on a target and the row of aliens.
 *  A plain race shows none of it. As in hud.ts only the mark moves in every picture (`mark`), everything else changes with the clock (`look`), and only what changed is touched. */
import { keyed, stepped, watch } from './diff.ts';
import { flag, h, moves, shown, svg, text } from './dom.ts';
import { alienSign, droneSign, lampSign, rocketSign } from './faces.ts';
import { hex, type Input } from './format.ts';
import type { FightHud, UiModel } from './types.ts';

const RING = '<svg viewBox="-24 -24 48 48" aria-hidden="true"><circle class="bed" r="21"/><circle class="arc" r="21" pathLength="1" transform="rotate(-90)"/></svg>';
const left = stepped(100, v => String(Math.round((1 - v) * 100) / 100)), part = stepped(100, String), size = stepped(50, String);
const unit = (v: number) => Math.min(1, Math.max(0, v || 0));

/** Fills up with energy, is a full yellow disc when the skill can be used and runs back while it works. Also the edge of the skill button on touch screens. */
export function createRing(...inside: (Node | string)[]) {
  const face = svg(RING), arc = face.querySelector<SVGCircleElement>('.arc')!, el = h('span', { class: 'energy' }, face, ...inside);
  const fill = watch((v: string) => { arc.style.strokeDashoffset = v; }), ready = flag(el, 'ready'), run = flag(el, 'run');
  return { el, update(energy: number, active: number) { ready(energy >= .999 && active <= 0); run(active > 0); fill(left(unit(active > 0 ? active : energy))); } };
}

export function createFight() {
  const key = h('kbd'), setKey = text(key), ring = createRing(key);
  const name = h('strong'), setName = text(name), state = h('small'), setState = text(state), words = h('span', { class: 'words' }, name, state);
  const skill = h('div', { class: 'skillring' }, words, ring.el), charged = flag(skill, 'ready'), running = flag(skill, 'run');
  const rounds = Array.from({ length: 6 }, () => svg(rocketSign)), launchKey = h('kbd'), setLaunchKey = text(launchKey), rockets = h('span', { class: 'rockets' }, launchKey, ...rounds), armed = shown(rockets);
  const loaded = watch((n: number) => { rounds.forEach((r, i) => r.classList.toggle('gone', i >= n)); });
  const flight = h('i'), drone = h('span', { class: 'drone' }, svg(droneSign), flight), flying = shown(drone), droneLeft = watch((v: string) => { flight.style.scale = `${v} 1`; });
  const arms = h('div', { class: 'arms' }, drone, rockets);

  const tank = h('i'), fuel = h('div', { class: 'fuel' }, 'Jets', h('span', null, tank)), hasJets = shown(fuel), fuelLeft = watch((v: string) => { tank.style.scale = `${v} 1`; }), low = flag(fuel, 'low');

  const mark = svg('<svg viewBox="-40 -40 80 80" aria-hidden="true"><path class="corners" d="M-30-18V-30H-18M18-30H30V-18M30 18V30H18M-18 30H-30V18"/><circle class="arc" r="21" pathLength="1" transform="rotate(-90)"/><path class="point" d="M0-5L5 0 0 5-5 0z"/></svg>');
  const markArc = mark.querySelector<SVGCircleElement>('.arc')!, prey = h('span'), setPrey = text(prey), lock = moves(h('div', { class: 'lock' }, mark, prey)), aiming = flag(lock, 'on'), locked = flag(lock, 'locked');
  let atX = NaN, atY = NaN; const close = watch((v: string) => { mark.style.scale = v; }), held = watch((v: string) => { markArc.style.strokeDashoffset = v; });

  const foes = h('div', { class: 'foes' }), hasFoes = shown(foes);
  const row = keyed<FightHud['foes'][number], ReturnType<typeof foe>>(f => f.id, () => { const f = foe(); foes.append(f.el); return f; }, f => f.el.remove());
  const eachFoe = (v: ReturnType<typeof foe>, f: FightHud['foes'][number]) => v.update(f);

  const hurt = h('div', { class: 'hurt' }), pain = watch((v: string) => { hurt.style.opacity = v; });
  const warn = h('p', { class: 'warn' }, h('strong', null, 'The mothership takes aim'), h('span', null, 'Stay off the glowing spots')), warned = flag(warn, 'on');
  const lampKey = h('kbd'), setLampKey = text(lampKey), lamp = h('div', { class: 'lampsign' }, svg(lampSign), h('span', null, lampKey, ' lamp')), hasLamp = shown(lamp), lit = flag(lamp, 'lit');
  const hasSkill = shown(skill), hasArms = shown(arms);
  const none: FightHud['foes'] = [];

  return {
    skill, arms, fuel, lock, foes, hurt, warn, lamp,
    look(m: UiModel, by: Input): void {
      const f = m.hud.fight, on = !!f, lying = !!m.crash;
      hasSkill(on && f.canSkill); hasArms(on);
      hasLamp(!!m.hud.lamp); lit(!!m.hud.lamp?.on); setLampKey(by === 'pad' ? 'R3' : 'T');
      hasJets(on && f.fuel >= 0); hasFoes(on && f.foes.length > 0); row(f?.foes ?? none, eachFoe);
      warned(on && f.warn && !lying); if (!f) return;
      const pad = by === 'pad', full = f.energy >= .999;
      setKey(pad ? 'B' : 'E'); setLaunchKey(pad ? 'LB' : 'X');
      ring.update(f.energy, f.active); setName(f.skill); charged(full && f.active <= 0); running(f.active > 0); setState(f.active > 0 ? '' : full ? 'Ready' : '');
      armed(f.ammo > 0); loaded(f.ammo); flying(f.drone > 0); droneLeft(part(unit(f.drone)));
      if (f.fuel >= 0) { fuelLeft(part(unit(f.fuel))); low(f.fuel < .25); }
    },
    /** What sticks to somebody in the picture or fades from one to the next. */
    mark(m: UiModel): void {
      const f = m.hud.fight, l = f && !m.crash ? f.lock : null; pain(size(f ? unit(f.hurt) : 0)); aiming(!!l); if (!l) return;
      const hold = unit(l.hold), done = hold >= .999, x = Math.round(l.x * 2) / 2, y = Math.round(l.y * 2) / 2;
      if (x !== atX || y !== atY) lock.style.transform = `translate(${atX = x}px, ${atY = y}px)`; close(size(1.7 - .7 * hold)); held(left(hold)); locked(done); setPrey(done ? l.name : '');
    },
  };
}

function foe() {
  const pips = h('span', { class: 'pips' }), el = h('span', { class: 'foe' }, svg(alienSign), pips);
  const color = watch((c: number) => { el.style.setProperty('--c', hex(c)); }), out = flag(el, 'out'), front = flag(el, 'front');
  const most = watch((n: number) => { pips.replaceChildren(...Array.from({ length: Math.min(6, n) }, () => h('i'))); });
  const hits = watch((n: number) => { [...pips.children].forEach((p, i) => p.classList.toggle('lost', i >= n)); });
  // a hit shows on the row as well: the head jumps once
  let had = -1;
  return {
    el,
    update(f: FightHud['foes'][number]) {
      if (most(f.max)) had = -1;
      if (hits(f.hp) && had > f.hp) el.animate([{ scale: '1.5' }, { scale: '1' }], { duration: 320, easing: 'ease-out' });
      had = f.hp; color(f.color); out(f.hp <= 0); front(f.ahead && f.hp > 0);
    },
  };
}
