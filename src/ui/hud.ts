/** The numbers over the ride. In every picture only names and marks move, which stick to people; everything else changes with the tenths of the clock, as often as anybody can read it.
 *  So nine of ten pictures leave the document as it is, and the browser has nothing to lay out, paint or put together. */
import { createAhead } from './ahead.ts';
import { drawn } from './controls.ts';
import { keyed, stepped, watch } from './diff.ts';
import { flag, h, moves, shown, svg, text } from './dom.ts';
import { createFight } from './fight.ts';
import { alienSign } from './faces.ts';
import { createDots, figures, thousands } from './figures.ts';
import { forInput, hex, unitName, type Input } from './format.ts';
import type { HudModel, UiModel } from './types.ts';

const size = stepped(20, String), KMH = 3.6, MPH = 2.2369363;
/** Longest time between two looks at everything, ms: before the start and after the finish the clock stands still. */
const BEAT = 120;

export function createHud() {
  const clock = h('div', { class: 'clock' }), time = figures(clock);
  const place = h('div', { class: 'place' }), mine = text(place), of = h('small', null, ' / '), field = text(of); place.append(of);
  const course = h('div', { class: 'course' }), dots = createDots(course), section = h('div', { class: 'section' }), sectionText = text(section);
  const speed = h('div', { class: 'speed' }), fast = h('b'), pace = figures(fast), unit = h('small'), unitText = text(unit), draft = h('span', { class: 'draft' }, 'Draft');
  speed.append(fast, unit, draft);
  const score = h('div', { class: 'score' }), points = figures(score);
  const hint = h('p', { class: 'hint' }), tags = h('div', { class: 'tags' }), ahead = createAhead(), fight = createFight();
  speed.prepend(fight.fuel);
  const el = h('div', { class: 'hud', 'aria-hidden': 'true' }, fight.hurt, fight.lock, tags, h('div', { class: 'race' }, clock, place, course, fight.foes, section), ahead.el, speed, fight.lamp, score, fight.skill, fight.arms, hint, fight.warn);

  const visible = flag(el, 'on'), hasPlace = shown(place), hintOn = flag(hint, 'on'), sectionOn = flag(section, 'on'), inDraft = flag(draft, 'on'), before = flag(clock, 'before'), noTags = flag(tags, 'off'), fights = flag(el, 'fights');
  const units = watch((u: 'mph' | 'kmh') => { unitText(unitName(u)); fast.classList.toggle('wide', u === 'kmh'); });
  let sectionUntil = 0, count = 0, countFrom = 0, tenth = -1, beat = -1e9, lying = false;
  const enterSection = watch((name: string) => { if (name) { sectionText(name); sectionUntil = performance.now() + 4200; } });
  let said = '', saidBy: Input = 'keys';
  const showHint = (t: string, by: Input) => {
    if (t && (t !== said || by !== saidBy)) { said = t; saidBy = by; hint.replaceChildren(...drawn(t) as string[]); }       // the coach has worded it for the keys, the pad or the glass    // the old line stays readable while it fades
    hintOn(t !== '');
  };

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

  /** Everything that is read and does not move with somebody. */
  function look(m: UiModel, now: number, by: Input, t: number): void {
    const u = m.hud, s = t / 10 | 0; time.set(`${s / 60 | 0}:${s % 60 < 10 ? '0' : ''}${s % 60}.${t % 10}`); before(u.clockMs < 0);
    fights(!!u.fight); hasPlace(u.of > 1); mine(String(u.place)); field(String(u.of));
    units(m.settings.units); pace.set(String(Math.round(u.speed * (m.settings.units === 'mph' ? MPH : KMH))));
    // points roll up to the new total instead of jumping
    const past = now - countFrom; if (u.score < count || past > 1000) count = u.score; else if (u.score > count) count = Math.min(u.score, count + Math.max(past / 16, (u.score - count) * (1 - Math.exp(-past / 95))));
    countFrom = now; points.set(thousands(Math.round(count)));
    inDraft(u.draft > .25);
    enterSection(u.section); sectionOn(now < sectionUntil && !m.crash);
    showHint(m.crash ? '' : u.hint, by);
    dots.draw(u.others); noTags(!!m.crash); fight.look(m, by);
  }

  return {
    el,
    update(m: UiModel, now: number, by: Input, message: { until: number; bottom: number; letters: number }): void {
      const u = m.hud, on = m.screen === 'ride' && u.visible && !m.paused, came = visible(on);
      if (!on) return;
      const t = Math.floor(Math.max(0, u.clockMs) / 100 + 1e-6), due = came || t !== tenth || now - beat > BEAT || lying !== !!m.crash; if (due) { tenth = t; beat = now; lying = !!m.crash; look(m, now, by, t); }
      if (!lying) { written.length = 0; below = now < message.until ? message.bottom : 0; beside = letter * (1 + .82 * message.letters); names(byDistance(u.tags, order), eachTag); }
      if (!due) ahead.draw(u.road, u.roadHeat, now);          // not in the same picture as the rest
      fight.mark(m);
    },
    dispose() { ahead.dispose(); lettering.disconnect(); for (const f of [time, pace, points, dots]) f.dispose(); },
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

function tag(layer: HTMLElement) {
  const name = h('span'), sign = svg(alienSign), el = moves(layer.appendChild(h('div', { class: 'tag' }, name)));
  name.append(sign);
  const setName = text(name), far = watch((v: boolean) => { sign.toggleAttribute('hidden', !v); }), color = watch((c: number) => { name.style.setProperty('--c', hex(c)); });
  const scale = watch((v: string) => { name.style.scale = v; }), clear = watch((v: string) => { el.style.opacity = v; }); let x = NaN, y = NaN;
  return {
    el, on: true,
    update(t: HudModel['tags'][number], on: boolean) {
      this.on = on; const d = t.dist, X = Math.round(t.x * 2) / 2, Y = Math.round(t.y * 2) / 2;
      setName(t.name); far(!!t.alien); color(t.color); if (on && (X !== x || Y !== y)) el.style.transform = `translate(${x = X}px, ${y = Y}px)`;          // one that is not there need not follow
      scale(size(Math.min(1, Math.max(.85, 1.05 - d / 160))));
      clear(size(!on ? 0 : Math.min(1, Math.max(0, (d - 2.5) / 3), Math.max(.7, 1.2 - d / 250))));
    },
  };
}
