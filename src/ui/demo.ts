/** Every screen of the interface over a still picture, with made-up data. Serve the repo with vite and open /src/ui/demo.html
 *  ?screen=ride&pic=sea|oaks|hills  &touch  &still (nothing moves)  &riders=12  &guest  &solo  &crash  &paused  &note
 *  Keys during the ride: 1 message, 2 crash, 3 news, C recording, Esc pause. */
import type { PlayerView } from '../net/types.ts';
import { paint, type Picture } from './demo-picture.ts';
import { createUi } from './index.ts';
import { defaultLook, palette } from './palette.ts';
import type { Screen, UiModel } from './types.ts';

const q = new URLSearchParams(location.search), has = (k: string) => q.has(k);
const canvas = document.querySelector<HTMLCanvasElement>('#picture')!, picture = (q.get('pic') ?? 'sea') as Picture;
const draw = () => paint(canvas, picture);
draw(); addEventListener('resize', draw);

const NAMES = ['Mira', 'Jo Alvarez', 'Sun-bleached Sam', 'Teo', 'Wilhelmina Wolfe', 'Kai', 'Ønskeberg Åse', 'Ruth', 'Bo', 'Priya N', 'Łukasz', 'Dana', 'Maximilian Stone', 'Io', 'Fern', 'Augusto'];
const count = Number(q.get('riders') ?? 6), solo = has('solo'), color = (i: number) => palette.shirt[(i * 3 + 1) % palette.shirt.length].color;
const players: PlayerView[] = NAMES.slice(0, count).map((name, i) => ({
  id: String(i), name, look: { ...defaultLook, shirt: color(i) }, status: i === 0 ? 'lobby' : i % 3 === 2 ? 'lobby' : 'ready', isSelf: i === 0, isHost: i === (has('guest') ? 1 : 0),
  finishMs: null, ping: i ? 18 + i * 37 % 160 : -1, lastSeen: 0,
}));
const rows = NAMES.slice(0, count).map((name, i) => ({
  id: String(i), name, timeMs: count > 4 && i === count - 1 ? null : 161380 + i * 3420 + i * i * 713, place: i + 1, score: Math.round(12480 * .93 ** i), self: i === 1, bot: i > 3, color: color(i), note: count > 4 && i === count - 1 ? 'Still riding' : '',
}));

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
  screen: (q.get('screen') ?? 'title') as Screen,
  loading: { progress: Number(q.get('p') ?? 0), label: 'Laying the road' }, unsupported: { title: '', text: '' },
  canPlayOnline: !has('note'), onlineNote: has('note') ? 'Playing together needs the Duskline server. This copy runs without one, so you can ride alone against rivals.' : '',
  name: 'Robin', look: { ...defaultLook },
  settings: { quality: 'auto', motionBlur: .6, fov: 62, units: 'mph', master: .8, effects: 1, music: .45, assist: .35, shake: .5, showStats: has('stats') },
  best: { timeMs: has('new') ? null : 161380, score: 12480 },
  hud: {
    visible: true, speed: 21.9, clockMs: 72340, score: 4260, place: 2, of: Math.max(6, count), road, roadHeat: heat, progress: .4,
    others: NAMES.slice(0, Math.max(6, count)).map((name, i) => ({ id: String(i), name, progress: .44 - i * .037, color: color(i), self: i === 1 })),
    section: 'Gull bends', slide: 0, tuck: 0, draft: has('draft') ? 1 : 0, hint: has('hint') ? q.get('hint') || 'Hold space before the bend to slide off speed' : '', recording: has('rec'),
    tags: has('notags') ? [] : [{ id: '0', name: 'Mira', x: 0, y: 0, dist: 14, color: color(0) }, { id: '2', name: 'Sun-bleached Sam', x: 0, y: 0, dist: 46, color: color(2) }],
    fight: null, lamp: null,
  },
  lobby: solo ? null : {
    code: 'amber-gull-42', link: 'https://duskline.example/ride/?room=amber-gull-42', status: (q.get('status') ?? 'online') as 'online', kind: 'server', players, isHost: !has('guest'), selfReady: false,
    settings: { mode: 0, bots: 3, traffic: 1, time: 0, skills: true, rockets: false, open: false }, canStart: !has('wait'), notice: '',
  },
  results: { rows, timeMs: has('dnf') ? null : 165513, best: has('best'), topSpeed: 27.3, score: 11587, online: !solo, isHost: !has('guest'), mode: 0, won: null, team: 'humans', unlocked: [] },
  fastest: has('nofast') ? [] : rows.slice(0, 6).map((r, i) => ({ id: r.id, name: r.name, ms: 158200 + i * 2210, color: r.color, self: i === 5 })),
  crash: has('crash') ? { title: 'Too fast for the bend', hint: 'Hold space sooner' } : null,
  paused: has('paused'), mode: 0, time: 0, unlocks: { rockets: false, aliens: false }, rooms: { list: [], busy: false }, touch: has('touch'), stats: '60 fps, 8.2 ms, 1920 x 1080',
};
if (has('paused') && solo) m.lobby = null;

const log: string[] = [], note = (what: string) => { log.push(what); };
const go = (screen: Screen) => { m.screen = screen; m.paused = false; };
const ui = createUi(document.querySelector<HTMLElement>('#ui')!, {
  ride() { note('ride'); m.lobby = null; go('ride'); start(); }, open(s) { note(`open ${s}`); go(s); },
  findRooms() { note('findRooms'); }, quickMatch() { note('quickMatch'); },
  createRoom() { note('createRoom'); go('lobby'); }, joinRoom(code) { note(`joinRoom ${code}`); m.lobby!.code = code; go('lobby'); }, leaveRoom() { note('leaveRoom'); go('friends'); },
  ready(on) { note(`ready ${on}`); m.lobby!.selfReady = on; players[0].status = on ? 'ready' : 'lobby'; }, start() { note('start'); go('ride'); start(); },
  raceSettings(s) { note(`race ${JSON.stringify(s)}`); Object.assign(m.lobby!.settings, s); },
  room() { note('room'); go('lobby'); }, again() { note('again'); go('ride'); start(); }, quit() { note('quit'); go('title'); }, resume() { note('resume'); m.paused = false; }, restart() { note('restart'); m.paused = false; start(); },
  profile(name, look) { note(`profile ${name} ${JSON.stringify(look)}`); m.name = name; m.look = look; }, settings(s) { note(`settings ${JSON.stringify(s)}`); m.settings = { ...m.settings, ...s }; },
  emote(id) { note(`emote ${id}`); }, clip() { note('clip'); }, mute() { note('mute'); ui.toast('Sound off'); }, lamp() { note('lamp'); }, fullscreen() { note('fullscreen'); if (document.fullscreenElement) void document.exitFullscreen(); else void document.documentElement.requestFullscreen(); },
  move() { note('move'); }, confirm() { note('confirm'); }, back() { note('back'); }, touch(c) { note(`touch ${JSON.stringify(c)}`); },
});

let began = performance.now() - m.hud.clockMs, s = 1310, before = performance.now(), scored = 0;
function start(): void { began = performance.now() + 3000; [3, 2, 1, 0].forEach((n, i) => setTimeout(() => ui.count(n), i * 1000)); }
addEventListener('keydown', e => {
  if (m.screen !== 'ride') return;
  if (e.code === 'Escape') m.paused = !m.paused; else if (e.code === 'Digit1') ui.flash('Close pass', '+150', { tone: 'good' }); else if (e.code === 'Digit2') m.crash = m.crash ? null : { title: 'Too fast for the bend', hint: 'Hold space sooner' }; else if (e.code === 'Digit3') ui.toast('Mira joined'); else if (e.code === 'KeyC') m.hud.recording = !m.hud.recording;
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
  ui.render(m);
}
const loop = (now: number) => { frame(now); requestAnimationFrame(loop); };
if (!has('hold')) requestAnimationFrame(loop);
Object.assign(window, { demo: { m, ui, log, frame, lookAhead } });
