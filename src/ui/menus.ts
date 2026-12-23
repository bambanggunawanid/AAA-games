/** Loading, title, rider, settings and the pause: everything that needs no other people. */
import { choice, field, help, item, MORE_KEYS, ONLINE_KEYS, percent, pictures, RIDE_KEYS, row, slider, swatches, TOUCH_HELP, view, type View } from './controls.ts';
import { watch } from './diff.ts';
import { h, shown, svg, text } from './dom.ts';
import { cleanName, raceTime } from './format.ts';
import { decks, emblem, wordmark } from './mark.ts';
import { palette, type ColorPart } from './palette.ts';
import type { Settings, UiActions, UiModel } from './types.ts';

export function loading(): View {
  const label = h('p', { class: 'label' }), say = text(label);
  const line = h('div', { class: 'sunset', role: 'progressbar', 'aria-label': 'Loading', 'aria-valuemin': 0, 'aria-valuemax': 100 }, h('i'), svg(emblem));
  const el = view('loading', line, label);
  let at = 0;
  const draw = watch((p: number) => { el.style.setProperty('--p', String(p)); line.setAttribute('aria-valuenow', String(Math.round(p * 100))); });
  return {
    el,
    update({ loading: { progress, label } }) {
      // files arrive in lumps, the sun should not
      const to = Math.min(1, Math.max(0, progress || 0));
      at = to < at ? to : at + (to - at) * .09;
      if (to - at < .002) at = to;
      draw(Math.round(at * 1000) / 1000);
      say(label);
    },
  };
}

export function unsupported(): View {
  const title = h('h1'), body = h('p', { class: 'say' }), setTitle = text(title), setBody = text(body);
  const el = view('unsupported', h('div', { class: 'sunset' }, h('i'), svg(emblem)), title, body);
  el.style.setProperty('--p', '1');
  return {
    el,
    update({ unsupported: u }) {
      setTitle(u.title || 'This browser cannot draw the ride');
      setBody(u.text || 'Duskline needs WebGPU. Open it in a current Chrome, Edge or Safari, on a computer or phone from the last few years.');
    },
  };
}

export function title(act: UiActions): View {
  const ride = item('Ride', () => act.ride(), { kind: 'lead' }), friends = item('Ride with friends', () => act.open('friends'));
  const rider = item('Rider', () => act.open('rider')), settings = item('Settings', () => act.open('settings'));
  const name = h('h1'); name.append(svg(wordmark));
  const el = view('title', name, h('nav', { class: 'menu' }, ride.el, friends.el, rider.el, settings.el),
    help('line keys', [...RIDE_KEYS, ['M', 'sound'], ['F', 'full screen']]), h('p', { class: 'help fingers' }, TOUCH_HELP));
  const best = watch((ms: number | null) => { ride.note(ms == null ? '' : `Best ${raceTime(ms)}`); });
  return {
    el, first: () => ride.el,
    update(m) {
      best(m.best.timeMs);
      friends.note(m.canPlayOnline ? '' : 'Not available here');
      rider.note(m.name);
    },
  };
}

export function rider(act: UiActions): View {
  let now: UiModel['look'] | null = null, name = '', waiting = 0;
  const wear = (change: Partial<UiModel['look']>) => { if (now) act.profile(name, now = { ...now, ...change }); };
  const send = () => { clearTimeout(waiting); waiting = 0; if (now) act.profile(name.trim() || 'Rider', now); };
  const who = field('Name', { max: 16, clean: cleanName, typed: t => { name = t; clearTimeout(waiting); waiting = window.setTimeout(send, 350); } });
  who.input.addEventListener('blur', () => { if (waiting) send(); });

  const body = choice<0 | 1>('Body', [[0, 'A'], [1, 'B']], v => wear({ who: v }));
  const part = (label: string, key: ColorPart) => {
    const s = swatches(label, palette[key], c => wear({ [key]: c }), key === 'wheels' ? 'wheels' : '');
    return { el: s.el, update: () => s.update(now![key]) };
  };
  const parts = [part('Shirt', 'shirt'), part('Pants', 'pants'), part('Helmet', 'helmet'), part('Shoes', 'shoes'), part('Skin', 'skin'), part('Hair', 'hair')];
  const wheels = part('Wheels', 'wheels');
  const board = pictures('Board', decks.map(d => ({ name: d.name, face: svg(d.art) })), i => wear({ board: i }));
  const back = item('Back', () => act.open('title'), { back: true });
  const el = view('rider', h('h1', null, 'Rider'), h('div', { class: 'scroll' }, who.el, body.el, ...parts.map(p => p.el), board.el, wheels.el), back.el);
  return {
    el, back: () => act.open('title'), first: () => body.el,
    update(m) {
      now = m.look;
      if (!waiting && document.activeElement !== who.input && name !== m.name) who.input.value = name = m.name;
      body.update(now.who ? 1 : 0);
      for (const p of parts) p.update();
      wheels.update();
      board.update(now.board);
    },
  };
}

export function settings(act: UiActions, back: () => void): View {
  const set = <K extends keyof Settings>(key: K) => (v: Settings[K]) => act.settings({ [key]: v });
  const rows = {
    quality: choice<Settings['quality']>('Picture', [['auto', 'Auto'], ['low', 'Low'], ['medium', 'Medium'], ['high', 'High'], ['ultra', 'Ultra']], set('quality')),
    motionBlur: percent('Motion blur', set('motionBlur')),
    fov: slider('Field of view', { min: 50, max: 90, step: 1, say: v => `${Math.round(v)}°` }, set('fov')),
    shake: percent('Camera shake', set('shake')),
    showStats: choice<boolean>('Frame rate', [[false, 'Hide'], [true, 'Show']], set('showStats')),
    units: choice<Settings['units']>('Speed in', [['mph', 'mph'], ['kmh', 'km/h']], set('units')),
    assist: percent('Steering help', set('assist')),
    master: percent('Volume', set('master')),
    effects: percent('Effects', set('effects')),
    music: percent('Music', set('music')),
  };
  const full = choice<boolean>('Full screen', [[false, 'Off'], [true, 'On']], () => act.fullscreen());
  full.show(!!document.fullscreenEnabled);
  const el = view('settings', h('h1', null, 'Settings'),
    h('div', { class: 'scroll' }, rows.quality.el, full.el, rows.motionBlur.el, rows.fov.el, rows.shake.el, rows.showStats.el,
      h('hr'), rows.units.el, rows.assist.el, h('hr'), rows.master.el, rows.effects.el, rows.music.el),
    item('Back', back, { back: true }).el);
  return {
    el, back,
    update({ settings: s }) {
      rows.quality.update(s.quality); rows.motionBlur.update(s.motionBlur); rows.fov.update(s.fov); rows.shake.update(s.shake); rows.showStats.update(s.showStats);
      rows.units.update(s.units); rows.assist.update(s.assist); rows.master.update(s.master); rows.effects.update(s.effects); rows.music.update(s.music);
      full.update(!!document.fullscreenElement);
    },
  };
}

export function paused(act: UiActions, openSettings: () => void): View {
  const again = item('Start over', () => act.restart()), note = h('p', { class: 'say' }, 'The race goes on while you are here.'), online = shown(note);
  const heading = h('h1'), say = text(heading);
  const alone = help('table keys', [...RIDE_KEYS, ...MORE_KEYS]), together = help('table keys', [...RIDE_KEYS, ...ONLINE_KEYS]), keysAlone = shown(alone), keysTogether = shown(together);
  const quiet = (label: string, go: () => void) => h('button', { type: 'button', class: 'quiet', click: go }, label);
  const el = view('paused', heading, note,
    h('nav', { class: 'menu' }, item('Ride on', () => act.resume()).el, again.el, item('Settings', openSettings).el, item('Leave the ride', () => act.quit()).el,
      row('entry small', quiet('Sound on or off', () => act.mute()), document.fullscreenEnabled && quiet('Full screen', () => act.fullscreen()), quiet('Film a clip', () => { act.clip(); act.resume(); }))),
    alone, together, h('p', { class: 'help fingers' }, TOUCH_HELP));
  return {
    el, back: () => act.resume(),
    update(m) {
      const room = !!m.lobby;
      online(room); keysAlone(!room); keysTogether(room);
      say(room ? 'Off the board' : 'Paused'); again.label(room ? 'Reset position' : 'Start over');        // online a restart only sets the rider back on the road
    },
  };
}
