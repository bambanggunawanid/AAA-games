/** Who rides, on what, and in which colours. Everything stays on the left, the rider stands on the right half of the picture. */
import { CHARACTERS, characterOf, GEAR, gearFor, SKILLS, usualLook, type GearId, type Stats } from '../game/roster.ts';
import type { Appearance } from '../net/types.ts';
import { choice, field, item, pictures, row, swatches, view, type View } from './controls.ts';
import { watch } from './diff.ts';
import { h, shown, svg, text } from './dom.ts';
import { face } from './faces.ts';
import { cleanName, share } from './format.ts';
import { decks } from './mark.ts';
import { swatchesFor, type ColorPart } from './palette.ts';
import type { UiActions } from './types.ts';

const STATS: readonly (readonly [keyof Stats, string])[] = [['speed', 'Speed'], ['grip', 'Grip'], ['push', 'Push'], ['balance', 'Balance']];
/** Suits and glowing boards have other names for the same colours. */
const PARTS: readonly (readonly [ColorPart, string, string])[] = [['shirt', 'Shirt', 'Suit'], ['pants', 'Pants', 'Legs'], ['helmet', 'Helmet', 'Crest'], ['shoes', 'Shoes', 'Boots'], ['skin', 'Skin', 'Skin'], ['hair', 'Hair', ''], ['wheels', 'Wheels', 'Glow']];

/** One row of portraits. Those that are still locked only show their outline and cannot be chosen. */
function cast(pick: (who: number) => void) {
  const inputs = CHARACTERS.map(c => h('input', { type: 'radio', name: 'dk-who', 'aria-label': c.name, change: () => pick(c.id) }));
  const el = row('cast', h('div', { class: 'set', role: 'radiogroup', 'aria-label': 'Rider' }, ...CHARACTERS.map((c, i) => h('label', { class: c.team === 'alien' ? 'far' : undefined }, inputs[i], svg(face(c.id))))));
  const note = h('p', { class: 'locked' }, 'Beat the aliens to ride as one of them'), locked = shown(note);
  const lock = watch((on: boolean) => { el.classList.toggle('shut', on); locked(on); CHARACTERS.forEach((c, i) => { if (c.team === 'alien') inputs[i].disabled = on; }); });
  return { el, note, update(who: number, open: boolean) { lock(!open); if (inputs[who] && !inputs[who].checked) inputs[who].checked = true; } };
}

export function rider(act: UiActions): View {
  let now: Appearance | null = null, name = '', waiting = 0;
  const wear = (change: Partial<Appearance>) => { if (now) act.profile(name.trim() || 'Rider', now = { ...now, ...change }); };
  const send = () => { clearTimeout(waiting); waiting = 0; if (now) act.profile(name.trim() || 'Rider', now); };
  const who = field('Name', { max: 16, clean: cleanName, typed: t => { name = t; clearTimeout(waiting); waiting = window.setTimeout(send, 350); } });
  who.input.addEventListener('blur', () => { if (waiting) send(); });

  // walking along the row must not cost anybody the colours chosen before
  const worn = new Map<number, Appearance>();
  const people = cast(id => { if (now) worn.set(now.who, now); wear(worn.get(id) ?? usualLook(id)); });
  const heading = h('h1'), setHeading = text(heading), role = h('span'), setRole = text(role), about = h('p', { class: 'about' }), setAbout = text(about);
  const bars = STATS.map(([key, label]) => {
    const bar = h('i'), el = h('li', null, label, bar), set = watch((v: number) => { bar.style.setProperty('--v', String(share(v))); el.setAttribute('aria-label', `${label} ${v} of 5`); });
    return { el, key, set };
  });
  const skillName = h('strong'), setSkill = text(skillName), skillSays = h('span'), setSkillSays = text(skillSays);

  const gearSays = h('p', { class: 'gearsays' }), setGearSays = text(gearSays);
  let gears = choice<GearId>('Rides', [], () => {});
  const gearPlace = h('div', { class: 'kit' }), colors = h('div', { class: 'colors' });
  let parts: { el: HTMLElement; update(): void }[] = [];
  const board = pictures('Board', decks.map(d => ({ name: d.name, face: svg(d.art) })), i => wear({ board: i })), hasBoard = shown(board.el);
  /** Each character has the own set of gear and colours, so these rows are made when somebody else steps up. */
  const stepUp = watch((id: number) => {
    const c = characterOf(id), alien = c.team === 'alien', skill = SKILLS[c.skill];
    setHeading(c.name); setRole(c.title); setAbout(c.about); setSkill(skill.name); setSkillSays(skill.about);
    for (const b of bars) b.set(c.stats[b.key]);
    gears = choice<GearId>('Rides', c.gears.map(g => [g, GEAR[g].name] as const), g => wear({ gear: g }));
    gearPlace.replaceChildren(gears.el, gearSays);
    parts = PARTS.filter(p => !alien || p[2]).map(([key, human, far]) => {
      const s = swatches(alien ? far : human, swatchesFor(id, key), v => wear({ [key]: v }), key === 'wheels' && !alien ? 'wheels' : '');
      return { el: s.el, update: () => s.update(now![key]) };
    });
    colors.replaceChildren(...parts.map(p => p.el));
    parts.at(-1)!.el.before(board.el);
  });

  const back = item('Back', () => act.open('title'), { back: true });
  const el = view('rider', h('header', null, heading, role), h('div', { class: 'scroll' }, people.el, people.note, about,
    h('ul', { class: 'stats4' }, ...bars.map(b => b.el)), h('p', { class: 'skill' }, skillName, skillSays), gearPlace, who.el, colors), back.el);
  return {
    el, back: () => act.open('title'), first: () => people.el,
    update(m) {
      now = m.look;
      if (!waiting && document.activeElement !== who.input && name !== m.name) who.input.value = name = m.name;
      const id = characterOf(now.who).id, gear = gearFor(id, now.gear);
      stepUp(id);
      people.update(id, m.unlocks.aliens);
      gears.update(gear); setGearSays(GEAR[gear].about);
      for (const p of parts) p.update();
      hasBoard(gear === 0 || gear === 2); board.update(now.board);
    },
  };
}
