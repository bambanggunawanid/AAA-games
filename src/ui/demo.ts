/** Every screen of the interface over a still picture, with made-up data. Serve the repo with vite and open /src/ui/demo.html
 *  ?screen=ride&pic=sea|oaks|hills  &touch  &still (nothing moves)  &riders=12  &guest  &solo  &crash  &paused  &note
 *  &app (inside the Android app) &cut=40 or &cut=0,0,40,0 (what a camera takes from the edges: left, top, right, bottom)
 *  &night &open (aliens and rockets unlocked) &who=2 &gear=1 &norooms &alien (against the aliens, also lobby and results) &lost
 *  &fight[=energy] &run=.6 (skill runs) &ammo=4 &drone=.5 &fuel=.4 &hurt=.8 &lock=.6 &foes=7 &warn
 *  &speed (what the speed test has found) &testing=.4 (while it runs)
 *  &nearby[=ride.example.com] (inside the Android app, with a server or without) &nowifi &alone (nobody found, only oneself in the lobby)
 *  Keys during the ride: 1 message, 2 crash, 3 news, C recording, Esc pause. */
import { characterOf, gearFor, SKILLS, usualLook } from '../game/roster.ts';
import type { OpenRoom, PlayerView } from '../net/types.ts';
import { paint, type Picture } from './demo-picture.ts';
import { createUi } from './index.ts';
import { defaultLook, palette } from './palette.ts';
import type { Screen, UiModel } from './types.ts';

const q = new URLSearchParams(location.search), has = (k: string) => q.has(k);
const canvas = document.querySelector<HTMLCanvasElement>('#picture')!, picture = (q.get('pic') ?? 'sea') as Picture;
const draw = () => paint(canvas, picture);
draw(); addEventListener('resize', draw);
if (has('night')) canvas.style.filter = 'brightness(.34) saturate(.45) hue-rotate(170deg)';

const num = (k: string, usual: number) => Number(q.get(k) || usual), fighting = has('alien'), night = has('night') ? 1 : 0, who = num('who', 0);
const NAMES = ['Mira', 'Jo Alvarez', 'Sun-bleached Sam', 'Teo', 'Wilhelmina Wolfe', 'Kai', 'Ønskeberg Åse', 'Ruth', 'Bo', 'Priya N', 'Łukasz', 'Dana', 'Maximilian Stone', 'Io', 'Fern', 'Augusto'];
const count = Number(q.get('riders') ?? 6), solo = has('solo'), color = (i: number) => palette.shirt[(i * 3 + 1) % palette.shirt.length].color;
const players: PlayerView[] = NAMES.slice(0, count).map((name, i) => ({
  id: String(i), name, look: { ...usualLook(i % 8), gear: gearFor(i % 8, i % 3), shirt: color(i) }, status: i === 0 ? 'lobby' : i % 3 === 2 ? 'lobby' : 'ready', isSelf: i === 0, isHost: i === (has('guest') ? 1 : 0),
  finishMs: null, ping: i ? 18 + i * 37 % 160 : -1, lastSeen: 0,
}));
const rows = NAMES.slice(0, count).map((name, i) => ({
  id: String(i), name, timeMs: count > 4 && i === count - 1 ? null : 161380 + i * 3420 + i * i * 713, place: i + 1, score: Math.round(12480 * .93 ** i), self: i === 1, bot: i > 3, alien: fighting && i > 3, color: color(i), note: count > 4 && i === count - 1 ? 'Still riding' : '',
}));

const ROOMS: OpenRoom[] = NAMES.slice(1, 1 + num('rooms', 5)).map((host, i) => ({ code: `gull-${i}`, host, riders: 1 + i * 5 % 16, mode: i % 2 as 0 | 1, time: (i % 3 === 1 ? 1 : 0), phase: (['lobby', 'racing', 'results', 'lobby', 'countdown'] as const)[i % 5] }));

/** As src/app/bench.ts writes it, only made up. */
const SPEED = `Duskline 0.1.0 (523455), speed test
ANGLE (ARM, Mali-G57 MC2, OpenGL ES 3.2 v1.r38p1)
WebGL 2 with clip control, small floats, ASTC, ETC2, slanted views, without clock, many draws at once
Android 14, web view 131.0.6778.135, 8 cores, 4 GB
Screen 2400 x 1080, 60 a second. Drawn 1600 x 720, picture low, detail 2 of 4

41.2 pictures a second, 7 % late, longest wait 84 ms. Held back by the graphics chip.

ms for a picture, graphics chip / processor
everything 24.4 / 14.1, at the end 25.0 / 14.3
half of the pixels 15.1 / 14.0
ground and sea 9.8 / 0.4
shadows 3.1 / 1.7
trees and houses 6.1 / 2.2
- leaves of that 4.4 / 0.8
grass 2.6 / 0.9
riders and cars 0.9 / 0.5
rest and overlaps 1.1 / 0.4
sky and passes 2.2 / 0.6
processor: ride 1.9, figures 2.2, choosing 3.1, telling the chip 5.6, interface 1.3
(chip by fences, slowest of all with driver and corners 24.9; processor for the parts: only telling the chip)

Pictures a second without: shadows 47, things 55, leaves 50, grass 45, ground 60, riders 42, interface 43; half of the pixels 60, only sky 60, nothing drawn 60
Set to detail 2 of 4, 84 %, 0.81 million pixels, 60 a second. It was detail 1, 50 %`;

/** Road ahead: the course as a curve of headings, read from where the rider is. */
const N = 56, road = new Float32Array(2 * N), heat = new Float32Array(N);
function lookAhead(s: number, speed: number): void {
  const bend = (u: number) => .012 * Math.sin(u / 47) + .022 * Math.max(0, Math.sin(u / 83 + 1)) ** 3 - .02 * Math.max(0, Math.sin(u / 71 + 4)) ** 5;
  let x = 0, y = 0, a = 0;
  for (let i = 0; i < N; i++) {
    road[2 * i] = x; road[2 * i + 1] = y;
    const k = bend(s + i * 4);
    a += k * 4; x += Math.sin(a) * 4; y += Math.cos(a) * 4;
    heat[i] = Math.min(1, Math.max(0, (speed * speed * Math.abs(k) - 5) / 9));
  }
}

const m: UiModel = {
  screen: (q.get('screen') ?? 'title') as Screen, app: has('app'),
  loading: { progress: Number(q.get('p') ?? 0), label: 'Laying the road' }, unsupported: { title: '', text: '' },
  canPlayOnline: !has('note'), onlineNote: has('note') ? 'Playing together needs the Duskline server. This copy runs without one, so you can ride alone against rivals.' : '',
  name: 'Robin', look: { ...usualLook(who), gear: gearFor(who, num('gear', usualLook(who).gear)) },
  settings: { quality: 'auto', upscaling: 'auto', sharpness: .5, smooth: 60, motionBlur: .6, fov: 62, units: 'mph', master: .8, effects: 1, music: .45, assist: .35, shake: .5, showStats: has('stats'), buzz: true },
  best: { timeMs: has('new') ? null : 161380, score: 12480 },
  hud: {
    visible: true, speed: 21.9, clockMs: 72340, score: 4260, place: 2, of: Math.max(6, count), road, roadHeat: heat, progress: .4,
    others: NAMES.slice(0, Math.max(6, count)).map((name, i) => ({ id: String(i), name, progress: .44 - i * .037, color: color(i), self: i === 1 })),
    section: 'Gull bends', slide: 0, tuck: 0, draft: has('draft') ? 1 : 0, hint: has('hint') ? q.get('hint') || 'Hold space before the bend to slide off speed' : '', recording: has('rec'),
    tags: has('notags') ? [] : [{ id: '0', name: 'Mira', x: 0, y: 0, dist: 14, color: color(0) }, { id: '2', name: 'Sun-bleached Sam', x: 0, y: 0, dist: 46, color: color(2) }],
    fight: has('fight') || fighting ? {
      canSkill: !has('noskill'), canShove: !has('noskill'), energy: q.get('fight') ? num('fight', 1) : .62, skill: SKILLS[characterOf(who).skill].name, active: num('run', 0), ammo: num('ammo', 0), drone: num('drone', 0), fuel: has('fuel') ? num('fuel', .7) : -1, hurt: num('hurt', 0),
      lock: has('lock') ? { x: 0, y: 0, hold: num('lock', 1), name: 'Zix 2' } : null, warn: has('warn'),
      foes: NAMES.slice(0, num('foes', fighting ? 7 : 0)).map((name, i) => ({ id: `a${i}`, name, hp: [3, 2, 0, 1, 3, 3, 2][i % 7], max: 3, color: [0x7c5cff, 0xff8a3c][i % 2], ahead: i < 3 })),
    } : null, lamp: night ? { on: !has('dark') } : null,
  },
  lobby: solo ? null : {
    code: 'amber-gull-42', link: 'https://duskline.example/ride/?room=amber-gull-42', status: (q.get('status') ?? 'online') as 'online', kind: 'server', players, isHost: !has('guest'), selfReady: false,
    settings: { mode: fighting ? 1 : 0, bots: 3, traffic: 1, time: night, skills: true, rockets: false, open: has('everybody') }, phase: has('riding') ? 'racing' : 'lobby', canStart: !has('wait') && !has('riding'), notice: '',
  },
  results: { rows, timeMs: has('dnf') ? null : 165513, best: has('best'), topSpeed: 27.3, score: 11587, online: !solo, isHost: !has('guest'), mode: fighting ? 1 : 0, won: fighting ? has('lost') ? 'aliens' : 'humans' : null, team: 'humans',
    unlocked: has('gained') ? ['Rocket crates in every race', 'Zix and Brugg as riders'] : [] },
  fastest: has('nofast') ? [] : rows.slice(0, 6).map((r, i) => ({ id: r.id, name: r.name, ms: 158200 + i * 2210, color: r.color, self: i === 5 })),
  crash: has('crash') ? { title: 'Too fast for the bend', hint: 'Hold space sooner' } : null,
  paused: has('paused'), mode: fighting ? 1 : 0, time: night, unlocks: { rockets: has('open'), aliens: has('open') }, rooms: { list: has('norooms') ? [] : ROOMS, busy: false }, touch: has('touch'), lite: has('lite'), plain: has('plain'), drawn: false, stats: '60 fps, 8.2 ms, 1920 x 1080',
};
if (has('paused') && solo) m.lobby = null;
if (has('testing')) m.speed = { at: num('testing', .4), says: q.get('says') ?? 'No trees, no houses', bare: false, done: null };
if (m.screen === 'speed') m.speed = { at: 1, says: '', bare: false, done: { title: '41 pictures a second', lines: ['The screen of your phone could show 60. It is the graphics chip that needs longer. The ground takes the most time.', 'The picture is set to that now: detail 2 of 4, 84 % of the width and height, for an even 60.'], text: SPEED } };
if (has('app')) m.unsupported.press = ['Update the web view', () => note('store')];
if (has('cut')) q.get('cut')!.split(',').forEach((v, i) => document.documentElement.style.setProperty(`--cut-${'ltrb'[i]}`, `${v}px`));

const home = has('nearby') && !has('away');                               // a room on this phone
if (has('nearby')) {
  m.nearby = { wifi: !has('nowifi'), rooms: has('alone') ? [] : ROOMS.slice(0, num('near', 2)).map((r, i) => ({ ...r, at: `192.168.1.${30 + i}:8787` })), looking: has('looking'), note: has('nowifi') ? 'This phone is on no Wi-Fi. Join one, or switch on its hotspot and let your friends join that.' : '', server: q.get('nearby') ?? '', answers: !has('silent') };
  m.rooms.list = m.rooms.list.slice(num('near', 2));
  if (m.lobby) { m.lobby.link = home ? has('nowifi') ? '' : 'http://192.168.1.23:8787/?room=amber-gull-42' : 'http://192.168.1.30:8787/?room=amber-gull-42'; m.lobby.phone = home ? { address: has('nowifi') ? '' : 'http://192.168.1.23:8787' } : null; if (has('alone')) players.splice(1); m.lobby.settings.open = true; }
}

const log: string[] = [], note = (what: string) => { log.push(what); };
const go = (screen: Screen) => { m.screen = screen; m.paused = false; };
const ui = createUi(document.querySelector<HTMLElement>('#ui')!, {
  ride(mode = 0, time = 0) { note(`ride ${mode} ${time}`); m.mode = mode; m.time = time; m.lobby = null; go('ride'); start(); }, open(s) { note(`open ${s}`); go(s); },
  findRooms() { note('findRooms'); }, quickMatch() { note('quickMatch'); }, lookAround() { note('lookAround'); }, share(t) { note(`share ${t}`); }, openHere(...o) { note(`openHere ${o.join(' ')}`); go('lobby'); },
  joinNearby(at, code) { note(`joinNearby ${at} ${code}`); go('lobby'); }, server(at) { note(`server ${at}`); if (m.nearby) m.nearby.server = at; },
  createRoom(...o) { note(`createRoom ${o.join(' ')}`); go('lobby'); }, joinRoom(code) { note(`joinRoom ${code}`); m.lobby!.code = code; go('lobby'); }, leaveRoom() { note('leaveRoom'); go('friends'); },
  ready(on) { note(`ready ${on}`); m.lobby!.selfReady = on; players[0].status = on ? 'ready' : 'lobby'; }, start() { note('start'); go('ride'); start(); },
  raceSettings(s) { note(`race ${JSON.stringify(s)}`); Object.assign(m.lobby!.settings, s); },
  room() { note('room'); go('lobby'); }, again() { note('again'); go('ride'); start(); }, quit() { note('quit'); go('title'); }, resume() { note('resume'); m.paused = false; }, restart() { note('restart'); m.paused = false; start(); },
  profile(name, look) { note(`profile ${name} ${JSON.stringify(look)}`); m.name = name; m.look = look; }, settings(s) { note(`settings ${JSON.stringify(s)}`); m.settings = { ...m.settings, ...s }; },
  emote(id) { note(`emote ${id}`); }, clip() { note('clip'); }, mute() { note('mute'); ui.toast('Sound off'); }, lamp() { note('lamp'); if (m.hud.lamp) m.hud.lamp = { on: !m.hud.lamp.on }; }, fullscreen() { note('fullscreen'); if (document.fullscreenElement) void document.exitFullscreen(); else void document.documentElement.requestFullscreen(); },
  speedTest(on) { note(`speedTest ${on}`); m.speed = on ? { at: 0, says: 'Everything as it is', bare: false, done: null } : null; go(on ? 'ride' : 'settings'); }, async send(t) { note(`send ${t.length}`); return !has('nosend'); },
  move() { note('move'); }, confirm() { note('confirm'); }, back() { note('back'); }, touch(c) { note(`touch ${JSON.stringify(c)}`); },
});

let began = performance.now() - m.hud.clockMs, s = 1310, before = performance.now(), scored = 0;
function start(): void { began = performance.now() + 3000; [3, 2, 1, 0].forEach((n, i) => setTimeout(() => ui.count(n), i * 1000)); }
addEventListener('keydown', e => {
  if (m.screen !== 'ride') return;
  if (e.code === 'Escape' && !m.paused) m.paused = true; else if (e.code === 'Digit1') ui.flash('Close pass', '+150', { tone: 'good' }); else if (e.code === 'Digit2') m.crash = m.crash ? null : { title: 'Too fast for the bend', hint: 'Hold space sooner' }; else if (e.code === 'Digit3') ui.toast('Mira joined'); else if (e.code === 'KeyC') m.hud.recording = !m.hud.recording;
});

const still = has('still');
/** One frame. The model is changed in place, as the game does it. */
function frame(now: number): void {
  const u = m.hud, dt = Math.min(.1, (now - before) / 1000);
  before = now;
  if (!still) { u.speed = 19 + 7 * Math.sin(now / 4100); u.clockMs = now - began; s += u.speed * dt; if (now > scored) { scored = now + 4000; u.score += 150; } for (const o of u.others) o.progress = (o.progress + dt * .004) % 1; }
  lookAhead(s, u.speed);
  const w = innerWidth, h = innerHeight, sway = still ? 0 : Math.sin(now / 900) * 14;
  if (u.tags[0]) { u.tags[0].x = w * .47 + sway; u.tags[0].y = h * .47; u.tags[1].x = w * .57 - sway; u.tags[1].y = h * .43; }
  if (u.fight?.lock) { u.fight.lock.x = w * .57 - sway; u.fight.lock.y = h * .47; }
  ui.render(m);
}
const loop = (now: number) => { frame(now); requestAnimationFrame(loop); };
if (!has('hold')) requestAnimationFrame(loop);
Object.assign(window, { demo: { m, ui, log, frame, lookAhead } });
