/** The numbers over the ride. Runs every frame: single digits are swapped in place, everything else moves by transform. */
import { createAhead } from './ahead.ts';
import { drawn } from './controls.ts';
import { keyed, stepped, watch } from './diff.ts';
import { flag, h, shown, svg, text } from './dom.ts';
import { createFight } from './fight.ts';
import { alienSign } from './faces.ts';
import { forInput, hex, unitName, type Input } from './format.ts';
import type { HudModel, UiModel } from './types.ts';

const DIGIT = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'];
const half = stepped(2, v => `${v}px`), down = stepped(2, v => `translateY(${v}px)`), percent = stepped(10, v => `${v}%`), size = stepped(20, String);
const KMH = 3.6, MPH = 2.2369363;

/** Right aligned digits, one text node each. Tabular figures keep them still, and no strings are made while they run. */
function digits(parent: HTMLElement, length: number, comma = false) {
  const nodes: Text[] = [], last = new Int8Array(length).fill(-2);
  let mark: Text | null = null;
  for (let i = 0; i < length; i++) {
    if (comma && i === length - 3) mark = parent.appendChild(document.createTextNode(''));
    nodes.push(parent.appendChild(document.createTextNode('')));
  }
  return (value: number, least = 1): void => {
    for (let i = length - 1, v = value; i >= 0; i--, v = v / 10 | 0) {
      const d = v > 0 || length - i <= least ? v % 10 : -1;
      if (d === last[i]) continue;
      last[i] = d; nodes[i].data = d < 0 ? '' : DIGIT[d];
      if (mark && i === length - 4) mark.data = d < 0 ? '' : ',';
    }
  };
}

export function createHud() {
  const clock = h('div', { class: 'clock' }), minutes = digits(clock, 2);
  clock.append(':'); const seconds = digits(clock, 2);
  clock.append('.'); const tenths = digits(clock, 1);
  const place = h('div', { class: 'place' }), mine = digits(place, 2), of = h('small'); of.append(' / '); const field = digits(of, 2); place.append(of);
  const course = h('div', { class: 'course' }), section = h('div', { class: 'section' }), sectionText = text(section);
  const speed = h('div', { class: 'speed' }), fast = h('b'), speedDigits = digits(fast, 3), unit = h('small'), unitText = text(unit), draft = h('span', { class: 'draft' }, 'Draft');
  speed.append(fast, unit, draft);
  const score = h('div', { class: 'score' }), scoreDigits = digits(score, 6, true);
  const hint = h('p', { class: 'hint' }), tags = h('div', { class: 'tags' }), ahead = createAhead(), fight = createFight();
  speed.prepend(fight.fuel);
  const el = h('div', { class: 'hud', 'aria-hidden': 'true' }, fight.hurt, fight.lock, tags, h('div', { class: 'race' }, clock, place, course, fight.foes, section), ahead.el, speed, fight.lamp, score, fight.skill, fight.arms, hint, fight.warn);

  const visible = flag(el, 'on'), hasPlace = shown(place), hintOn = flag(hint, 'on'), sectionOn = flag(section, 'on'), inDraft = flag(draft, 'on'), before = flag(clock, 'before'), noTags = flag(tags, 'off'), fights = flag(el, 'fights');
  const units = watch((u: 'mph' | 'kmh') => { unitText(unitName(u)); fast.classList.toggle('wide', u === 'kmh'); });
  let sectionUntil = 0, count = 0, countFrom = 0;
  const enterSection = watch((name: string) => { if (name) { sectionText(name); sectionUntil = performance.now() + 4200; } });
  let said = '', saidBy: Input = 'keys';
  const showHint = (t: string, by: Input) => {
    if (t && (t !== said || by !== saidBy)) { said = t; saidBy = by; hint.replaceChildren(...drawn(t) as string[]); }       // the coach has worded it for the keys, the pad or the glass    // the old line stays readable while it fades
    hintOn(t !== '');
  };

  const dots = keyed<HudModel['others'][number], ReturnType<typeof dot>>(o => o.id, () => dot(course), d => d.el.remove());
  const eachDot = (d: ReturnType<typeof dot>, o: HudModel['others'][number]) => d.update(o);
  const names = keyed<HudModel['tags'][number], ReturnType<typeof tag>>(t => t.id, () => tag(tags), t => t.el.remove());
  // names never lie on each other or on a message: from near to far, one is written if it touches none of those before it
  const order: HudModel['tags'] = [], written: HudModel['tags'] = [];
  let letter = 16, middle = 0, below = 0, beside = 0;
  const lettering = new ResizeObserver(([e]) => { letter = parseFloat(getComputedStyle(tags).fontSize); middle = e.contentRect.width / 2; });
  lettering.observe(tags);
  const eachTag = (t: ReturnType<typeof tag>, m: HudModel['tags'][number]) => {
    const room = letter * (t.on ? 1 : 1.3);     // a name that had to go comes back a little later, so nothing flickers
    let free = m.y - room * 1.7 > below || Math.abs(m.x - middle) > beside + room * .25 * m.name.length;
    for (let i = 0; i < written.length && free; i++) free = Math.abs(written[i].y - m.y) > room * 1.6 || Math.abs(written[i].x - m.x) > room * (1 + .25 * (written[i].name.length + m.name.length));
    if (free && m.dist > 3) written.push(m);
    t.update(m, free);
  };

  return {
    el,
    update(m: UiModel, now: number, by: Input, message: { until: number; bottom: number; letters: number }): void {
      const u = m.hud, on = m.screen === 'ride' && u.visible && !m.paused;
      visible(on);
      if (!on) return;
      const t = Math.floor(Math.max(0, u.clockMs) / 100 + 1e-6), s = t / 10 | 0;
      minutes(s / 60 | 0); seconds(s % 60, 2); tenths(t % 10); before(u.clockMs < 0);
      fights(!!u.fight); hasPlace(u.of > 1); mine(u.place); field(u.of);
      units(m.settings.units); speedDigits(Math.round(u.speed * (m.settings.units === 'mph' ? MPH : KMH)));
      // points roll up to the new total instead of jumping
      if (u.score < count || now - countFrom > 1000) count = u.score; else if (u.score > count) count = Math.min(u.score, count + Math.max(1, (u.score - count) * .16));
      countFrom = now; scoreDigits(Math.round(count));
      inDraft(u.draft > .25);
      enterSection(u.section); sectionOn(now < sectionUntil && !m.crash);
      showHint(m.crash ? '' : u.hint, by);
      dots(u.others, eachDot);
      noTags(!!m.crash); written.length = 0; below = now < message.until ? message.bottom : 0; beside = letter * (1 + .82 * message.letters);
      names(byDistance(u.tags, order), eachTag);
      ahead.draw(u.road, u.roadHeat, now); fight.update(m, by);
    },
    dispose() { ahead.dispose(); lettering.disconnect(); },
  };
}

/** Sorts into the same array every frame. The riders hardly change their order, so this costs next to nothing. */
function byDistance(tags: HudModel['tags'], order: HudModel['tags']): HudModel['tags'] {
  order.length = tags.length;
  for (let i = 0; i < tags.length; i++) {
    let at = i;
    for (; at > 0 && order[at - 1].dist > tags[i].dist; at--) order[at] = order[at - 1];
    order[at] = tags[i];
  }
  return order;
}

/** As wide as the line it runs on, so its place is a percentage and needs no measuring. */
function dot(line: HTMLElement) {
  const el = line.appendChild(h('span', { class: 'dot' })), color = watch((c: number) => { el.style.setProperty('--c', hex(c)); }), self = flag(el, 'self');
  const move = watch((at: string) => { el.style.translate = at; });
  return { el, update(o: HudModel['others'][number]) { color(o.color); self(o.self); move(percent(Math.min(1, Math.max(0, o.progress)) * 100)); } };
}

function tag(layer: HTMLElement) {
  const name = h('span'), sign = svg(alienSign), el = layer.appendChild(h('div', { class: 'tag' }, name));
  name.append(sign);
  const setName = text(name), far = watch((v: boolean) => { sign.toggleAttribute('hidden', !v); }), color = watch((c: number) => { name.style.setProperty('--c', hex(c)); });
  const x = watch((v: string) => { el.style.translate = v; }), y = watch((v: string) => { el.style.transform = v; }), scale = watch((v: string) => { name.style.scale = v; }), clear = watch((v: string) => { el.style.opacity = v; });
  return {
    el, on: true,
    update(t: HudModel['tags'][number], on: boolean) {
      this.on = on;
      setName(t.name); far(!!t.alien); color(t.color); x(half(t.x)); y(down(t.y));
      const d = t.dist;
      scale(size(Math.min(1, Math.max(.85, 1.05 - d / 160))));
      clear(size(!on ? 0 : Math.min(1, Math.max(0, (d - 2.5) / 3), Math.max(.7, 1.2 - d / 250))));
    },
  };
}
