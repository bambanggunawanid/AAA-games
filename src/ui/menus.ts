/** Loading, title, the choice of a ride, settings and the pause: everything that needs no other people. */
import { characterOf, isAlien } from '../game/roster.ts';
import { choice, FIGHT_KEYS, help, item, MORE_KEYS, ONLINE_KEYS, PAD_KEYS, PAUSE_TOUCH_HELP, percent, RIDE_KEYS, row, slider, TOUCH_HELP, view, type View } from './controls.ts';
import { watch } from './diff.ts';
import { h, shown, svg, text } from './dom.ts';
import { raceTime } from './format.ts';
import { emblem, wordmark } from './mark.ts';
import { speedRow } from './speed.ts';
import type { Settings, UiActions } from './types.ts';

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
  const title = h('h1'), body = h('p', { class: 'say' }), setTitle = text(title), setBody = text(body); let go = () => {};
  const press = item('', () => go()), el = view('unsupported', h('div', { class: 'sunset' }, h('i'), svg(emblem)), title, body, press.el);
  el.style.setProperty('--p', '1');
  return {
    el,
    update({ unsupported: u, app }) {
      press.show(!!u.press); if (u.press) { press.label(u.press[0]); go = u.press[1]; } setTitle(u.title || (app ? 'This phone cannot draw the ride' : 'This browser cannot draw the ride'));
      setBody(u.text || (app ? 'It is drawn by the web view of this phone, and that is too old or too weak. The store may have a newer one.' : 'Duskline needs WebGPU or WebGL 2. Open it in a current Chrome, Edge, Firefox or Safari, on a computer or phone from the last few years.'));
    },
  };
}

export function title(act: UiActions, chooseRide: () => void): View {
  const ride = item('Ride', chooseRide, { kind: 'lead' }), friends = item('Ride with friends', () => act.open('friends'));
  const rider = item('Rider', () => act.open('rider')), settings = item('Settings', () => act.open('settings'));
  const name = h('h1'); name.append(svg(wordmark));
  const el = view('title', name, h('nav', { class: 'menu' }, ride.el, friends.el, rider.el, settings.el),
    help('line keys', [...RIDE_KEYS, ['E', 'skill'], ['M', 'sound'], ['F', 'full screen']]), help('line pad', PAD_KEYS.slice(0, 5)), h('p', { class: 'help fingers' }, TOUCH_HELP));
  const best = watch((ms: number | null) => { ride.note(ms == null ? '' : `Best ${raceTime(ms)}`); });
  return {
    el, first: () => ride.el,
    update(m) {
      best(m.best.timeMs);
      friends.note(m.canPlayOnline ? '' : 'Not available here');
      rider.note(`${m.name} as ${characterOf(m.look.who).name}`);
    },
  };
}

/** What kind of ride, and in which light. The word that was used last is where the focus starts. */
export function choose(act: UiActions, back: () => void): View {
  let time: 0 | 1 = 0, mode: 0 | 1 = 0;
  const light = choice<0 | 1>('Time of day', [[0, 'Sunset'], [1, 'Night']], t => { time = t; });
  const race = item('Race', () => act.ride(0, time), { kind: 'lead', note: 'First to the beach' }), fight = item('Against the aliens', () => act.ride(1, time), { kind: 'lead', note: 'Keep the beach for Earth' });
  const last = watch((t: 0 | 1) => { time = t; });
  return {
    el: view('choose', h('h1', null, 'Ride'), light.el, h('nav', { class: 'menu' }, race.el, fight.el), item('Back', back, { back: true }).el),
    back, first: () => mode ? fight.el : race.el,
    update(m) { mode = m.mode; last(m.time); light.update(time); fight.note(isAlien(m.look.who) ? 'Needs a human rider' : m.unlocks.aliens ? 'Keep the beach for Earth' : 'Win to unlock new riders'); },
  };
}

/** One line under the row says what a choice means. */
const PICTURES: Record<Settings['quality'], string> = {
  auto: 'Picks what this device can draw smoothly.', least: 'For devices that run out of memory: smaller pictures, and only a part of the land.', low: 'For tablets, phones and older laptops.', medium: 'Soft shadows, thick grass, haze in the light.',
  high: 'Adds light that bounces, reflections in water, glass and paint, shadows from your lamp, leaves and dust in the air.',
  ultra: 'Everything on: shadows from four lamps, depth in gravel and soil, the thickest grass, the finest sea. For strong graphics cards.',
}, SCALES: Record<Settings['upscaling'], string> = {
  auto: 'The idea of DLSS for every graphics card: draws fewer pixels when it must and rebuilds the rest from earlier frames.', native: 'Draws every pixel.',
  quality: 'Draws two thirds of the width and height and rebuilds the rest.', balanced: 'Draws a little more than half of the width and height and rebuilds the rest.', performance: 'Draws half of the width and height and rebuilds the rest. The fastest.',
};

export function settings(act: UiActions, back: () => void): View {
  const set = <K extends keyof Settings>(key: K) => (v: Settings[K]) => act.settings({ [key]: v });
  const rows = {
    quality: choice<Settings['quality']>('Picture', [['auto', 'Auto'], ['least', 'Least'], ['low', 'Low'], ['medium', 'Medium'], ['high', 'High'], ['ultra', 'Ultra']], set('quality')),
    simple: choice<Settings['quality']>('Picture', [['low', 'Low'], ['least', 'Least']], set('quality')),          // all there is over WebGL
    upscaling: choice<Settings['upscaling']>('Smart upscaling', [['auto', 'Auto'], ['native', 'Native'], ['quality', 'Quality'], ['balanced', 'Balanced'], ['performance', 'Performance']], set('upscaling')),
    sharpness: percent('Sharpness', set('sharpness')),
    smooth: choice<Settings['smooth']>('Aim for', [[30, '30 frames'], [60, '60 frames'], [120, '120 frames']], set('smooth')),
    motionBlur: percent('Motion blur', set('motionBlur')),
    fov: slider('Field of view', { min: 50, max: 90, step: 1, say: v => `${Math.round(v)}°` }, set('fov')),
    shake: percent('Camera shake', set('shake')),
    buzz: choice<boolean>('Vibration', [[true, 'On'], [false, 'Off']], set('buzz')),
    showStats: choice<boolean>('Frame rate', [[false, 'Hide'], [true, 'Show']], set('showStats')),
    units: choice<Settings['units']>('Speed in', [['mph', 'mph'], ['kmh', 'km/h']], set('units')),
    assist: percent('Steering help', set('assist')),
    master: percent('Volume', set('master')),
    effects: percent('Effects', set('effects')),
    music: percent('Music', set('music')),
  };
  const about = h('p', { class: 'about' }), tell = text(about), how = h('p', { class: 'about' }), tellHow = text(how), showHow = shown(how);
  const crisp = shown(rows.sharpness.el), full = choice<boolean>('Full screen', [[false, 'Off'], [true, 'On']], () => act.fullscreen());
  // a phone shows four or five rows at once: there sound and vibration come first, and the picture, which looks after itself, last
  const picture = [rows.quality.el, rows.simple.el, about, rows.upscaling.el, how, rows.sharpness.el, rows.smooth.el, full.el, rows.motionBlur.el, rows.fov.el, rows.shake.el, rows.showStats.el], ride = [rows.units.el, rows.assist.el], sound = [rows.master.el, rows.effects.el, rows.music.el, rows.buzz.el];
  picture.splice(picture.indexOf(about) + 1, 0, ...speedRow(act));
  const made = h('p', { class: 'about' }), tellMade = text(made), showMade = shown(made);
  const [one, two, three] = matchMedia('(pointer: coarse)').matches ? [sound, ride, picture] : [picture, ride, sound];
  const el = view('settings', h('h1', null, 'Settings'), h('div', { class: 'scroll' }, ...one, h('hr'), ...two, h('hr'), ...three, made), item('Back', back, { back: true }).el);
  return {
    el, back,
    update({ settings: s, lite, app, version, plain }) {
      showMade(!!version); tellMade(version ? `Duskline ${version}` : '');                  // for whoever tells what does not work
      const least = s.quality === 'least'; rows.quality.show(!plain); rows.simple.show(plain); rows.quality.update(s.quality); rows.simple.update(least ? 'least' : 'low'); const heavy = !lite && !/^(least|low)$/.test(s.quality); rows.upscaling.show(heavy); showHow(heavy); crisp(heavy); tell(plain && !least ? `This ${app ? 'phone' : 'browser'} draws with WebGL, which only knows the light picture.` : PICTURES[s.quality]); tellHow(SCALES[s.upscaling]);          // the light way of drawing has neither
       rows.upscaling.update(s.upscaling); rows.sharpness.update(s.sharpness); rows.smooth.update(s.smooth); rows.motionBlur.update(s.motionBlur); rows.fov.update(s.fov); rows.shake.update(s.shake); rows.buzz.update(s.buzz); rows.buzz.show(app); rows.showStats.update(s.showStats);
      rows.units.update(s.units); rows.assist.update(s.assist); rows.master.update(s.master); rows.effects.update(s.effects); rows.music.update(s.music);
      full.update(!!document.fullscreenElement); full.show(!app && !!document.fullscreenEnabled);          // the app always fills the screen
    },
  };
}

export function paused(act: UiActions, openSettings: () => void): View {
  const again = item('Start over', () => act.restart()), note = h('p', { class: 'say' }, 'The race goes on while you are here.'), online = shown(note);
  const heading = h('h1'), say = text(heading);
  const alone = help('table keys', [...RIDE_KEYS, ...FIGHT_KEYS, ...MORE_KEYS]), together = help('table keys', [...RIDE_KEYS, ...FIGHT_KEYS, ...ONLINE_KEYS]), keysAlone = shown(alone), keysTogether = shown(together);
  const quiet = (label: string, go: () => void) => h('button', { type: 'button', class: 'quiet', click: go }, label), full = quiet('Full screen', () => act.fullscreen()), fullShown = shown(full);
  const el = view('paused', heading, note,
    h('nav', { class: 'menu' }, item('Ride on', () => act.resume()).el, again.el, item('Settings', openSettings).el, item('Leave the ride', () => act.quit()).el,
      row('entry small', quiet('Sound on or off', () => act.mute()), full, quiet('Film a clip', () => { act.clip(); act.resume(); }))),
    alone, together, help('table pad', PAD_KEYS), h('p', { class: 'help fingers' }, PAUSE_TOUCH_HELP));
  return {
    el, back: () => act.resume(),
    update(m) {
      const room = !!m.lobby;
      online(room); keysAlone(!room); keysTogether(room); fullShown(!m.app && !!document.fullscreenEnabled);
      say(room ? 'Off the board' : 'Paused'); again.label(room ? 'Reset position' : 'Start over');        // online a restart only sets the rider back on the road
    },
  };
}
