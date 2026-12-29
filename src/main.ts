/** Opens the page: interface first, then the graphics card, then the world, then the game loop. */
import './app/app.css';
import { host } from './app/host.ts';
import { createAudio } from './audio/index.ts';
import { createGame, type Game } from './app/game.ts';
import { createRescue, inShort } from './app/rescue.ts';
import { createStage } from './app/stage.ts';
import { openStore } from './app/store.ts';
import { createEngine, type Engine } from './engine/engine.ts';
import { createGpu } from './engine/gpu.ts';
import { qualityFor } from './engine/quality.ts';
import { createInput } from './game/input.ts';
import { type Solid, hazardsInPieces } from './game/obstacles.ts';
import { createTrack } from './game/track.ts';
import type { Track, TrackData } from './game/types.ts';
import { cleanRoomCode } from './net/index.ts';
import { openNative } from './net/native-socket.ts';
import { createNearby } from './app/nearby.ts';
import { createUi } from './ui/index.ts';
import type { UiActions, UiModel } from './ui/types.ts';

const BASE = './assets/', query = new URLSearchParams(location.search), test = query.has('test');
const canvas = document.getElementById('view') as HTMLCanvasElement, store = openStore(), saved = store.data;
if (query.has('light')) { Object.assign(saved, { light: true, step: 0, pace: {} }); saved.settings.quality = 'least'; store.save(); const rest = new URLSearchParams(query); rest.delete('light'); try { history.replaceState(null, '', location.pathname + (rest.size ? `?${rest}` : '')); } catch { /* it is said again next time */ } }          // the app had to start the page again because the phone ran out of memory
const mobile = /android|iphone|ipad|mobile/i.test(navigator.userAgent) || (navigator.maxTouchPoints > 1 && matchMedia('(pointer: coarse)').matches);
const none = new Float32Array(0);
const model: UiModel = {
  screen: 'loading', app: host.app, version: host.version, loading: { progress: 0, label: '' }, unsupported: { title: '', text: '' }, canPlayOnline: true, onlineNote: '', name: saved.name, look: saved.look, settings: { ...saved.settings }, best: { ...saved.best },
  hud: { visible: false, speed: 0, clockMs: 0, score: 0, place: 0, of: 0, road: none, roadHeat: none, progress: 0, others: [], section: '', slide: 0, tuck: 0, draft: 0, hint: '', recording: false, tags: [], fight: null, lamp: null },
  lobby: null, results: null, fastest: [], crash: null, paused: false, mode: 0, time: 0, unlocks: saved.unlocks, rooms: { list: [], busy: false }, touch: mobile, lite: false, plain: false, drawn: false, stats: '',
};
let game: Game | null = null, engine: Engine | null = null, failed = false;
const actions = new Proxy({} as UiActions, { get: (_, key: keyof UiActions) => (...a: unknown[]) => (game?.actions[key] as ((...x: unknown[]) => void) | undefined)?.(...a) });
const ui = createUi(document.getElementById('ui')!, actions), audio = createAudio(`${BASE}audio/`, saved.settings.quality === 'least'), input = createInput(window, undefined, mobile ? 'touch' : 'keys', (strong, weak, ms) => { if (saved.settings.buzz) host.buzz(strong, weak, ms); }); input.active = false;

const restart: [string, () => void] = ['Start again', () => location.reload()];                       // a game on the home screen has no button of a browser for that
const stop = (title: string, text: string, press?: [string, () => void]) => { failed = true; model.unsupported = { title, text, press }; model.screen = 'unsupported'; canvas.classList.remove('on'); game = null; };
const invited = cleanRoomCode(query.get('room') ?? location.hash.slice(1));
if (mobile) addEventListener('contextmenu', e => { if (!/^(INPUT|TEXTAREA)$/.test((e.target as HTMLElement)?.tagName ?? '')) e.preventDefault(); });          // a thumb that rests is no wish for a menu
// a mouse counts from the moment it presses, a finger only when it lets go
for (const e of ['pointerdown', 'pointerup', 'keydown'] as const) addEventListener(e, () => void audio.unlock(), { capture: true, passive: true });
host.speaker((share, other) => { audio.allow(share); if (!share) game?.hidden(); if (other) ui.toast('Another app plays its music now. To hear both, turn Music off in the settings.'); });          // a ride alone waits meanwhile
document.addEventListener('visibilitychange', () => { if (document.hidden) game?.hidden(); });
addEventListener('keydown', e => { if (e.key.toLowerCase() === 'f' && !e.ctrlKey && !e.metaKey && !e.altKey && !/^(INPUT|TEXTAREA)$/.test((e.target as HTMLElement)?.tagName ?? '')) game?.actions.fullscreen(); const n = '1234'.indexOf(e.key); if (n >= 0 && e.key && !/^INPUT$/.test((e.target as HTMLElement)?.tagName ?? '')) game?.actions.emote(n); });
const phone = openNative().then(n => n && createNearby(n));                     // only the Android app has one
let still = 0, riding = false; const ride = (on: boolean) => { if (on !== riding) document.body.classList.toggle('riding', riding = on); }; addEventListener('pointermove', () => { still = 0; ride(false); });

// asked for when it has changed and once a second, for some phones tell it late, but not in every picture: before a browser answers it lays out the page
let wide = innerWidth, high = innerHeight, asked = 0; const measure = () => { wide = innerWidth; high = innerHeight; }; addEventListener('resize', measure);
/** How many pixels of the screen lie under the canvas. Worked out from the size of the window it can be one off, and then the browser smears the whole picture to make it fit. Safari does not tell. */
let exact: ResizeObserverSize | undefined; try { new ResizeObserver(e => { exact = e[0].devicePixelContentBoxSize?.[0]; }).observe(canvas, { box: 'device-pixel-content-box' }); } catch { /* then as well as it goes */ }
function size(): void {
  if (!engine) return; if (++asked % 60 === 0) measure(); const { lite } = engine.quality, k = Math.min(devicePixelRatio || 1, lite ? 4 : 2), w = Math.round(wide * k), h = Math.round(high * k);
  if (lite && exact && Math.abs(exact.inlineSize - w) < 9 && Math.abs(exact.blockSize - h) < 9) engine.resize(exact.inlineSize, exact.blockSize); else engine.resize(w, h);
}
let last = performance.now(), screen = ''; const gaps: number[] = [];
function show(): void { if (model.screen !== screen) { screen = model.screen; document.body.dataset.screen = screen; } ui.render(model); host.watch(model, audio.muted); }
function loop(t: number): void {
  requestAnimationFrame(loop); if (game && engine && !test && !engine.due(t)) return;                    // the light way leaves refreshes out, evenly
  const dt = Math.max(0, (t - last) / 1000); last = t; if (!game && dt > 0 && gaps.length < 600) gaps.push(dt * 1000);
  if (game && engine && !test) { engine.riding = model.screen === 'ride' && !model.paused; size(); game.step(t, dt); game.paint(); still += dt; ride(still > 1.6 && model.screen === 'ride' && !model.paused); keep(t); }
  show();
}
/** The pace that has proven right for this device, for the next visit; WebGL and WebGPU each have one. Only a ride tells, the title has less to draw. */
let rode = 0; function keep(t: number): void {
  const now = game!.state.ride && !model.paused ? engine!.found : null; if (!now) { rode = t; host.refresh(engine!.faster); return; } if (t - rode < 25000) return; rode = t - 20000;
  const way = engine!.g.gl ? 'gl' : 'gpu', was = saved.pace[way]; if (was?.fps === now.fps && was.step === now.step && Math.abs(was.pixels - now.pixels) < 0.02) return; saved.pace[way] = now; saved.step = now.step; store.save();
}
requestAnimationFrame(loop);

const rescue = createRescue({ mobile, store, over: () => failed, leave() { failed = true; game = null; } });
async function load(): Promise<void> {
  let light = false;
  const g = await createGpu((m, full) => {
    console.error('GPU:', m); if (failed) return; if (!full) { if (!game) rescue.other(); return; }
    // too little memory: the next start asks for less, and in the end for the least
    const was = saved.settings.quality, heavy = !light && (/^(medium|high|ultra)$/.test(was) || (was === 'auto' && !mobile && !saved.light)); saved.settings.quality = heavy ? 'low' : 'least'; store.save();
    stop('Not enough graphics memory', was === 'least' ? 'This device cannot hold the whole coast. Close other tabs and apps before you try again.' : `The next start uses ${heavy ? 'a lighter' : 'the lightest'} picture.`, restart);
  }, undefined, { canvas, first: rescue.first, force: query.has('gl'), plain: query.get('gl') === 'plain' });
  light = !!g.gl;                                // WebGL draws the light picture already
  rescue.watch(g, () => stop('The picture is gone', 'The graphics card stopped answering.', restart));
  let track!: Track; const quality = g.gl ? qualityFor(saved.settings.quality === 'least' ? 'least' : 'low', '', mobile) : qualityFor(saved.settings.quality === 'auto' && saved.light ? 'low' : saved.settings.quality, g.adapter, mobile); if (test) { quality.name = 'fixed'; quality.shadow = Number(query.get('shadow') ?? 1024); quality.scale = Number(query.get('scale') ?? 1); }
  engine = await createEngine(g, canvas, query.get('base') ?? BASE, async f => (track = createTrack(await f.json<TrackData>('world/track.json'))), quality, (p, label) => { model.loading = { progress: p, label }; }, test, saved.pace[g.gl ? 'gl' : 'gpu'] ?? saved.step);
  const stage = createStage(engine), world = engine, all = world.solids, kindOf = world.placed.flatMap(f => f.type.map(t => f.types[t])), early = world.placed[0].count;
  /** Only what is in the picture is solid. The list is made anew when more of the land has arrived. */
  let names: readonly string[] = [], solid: Solid[] = []; const obstacles = () => { const now = world.shared.scene.instances.names; if (now !== names) { names = now; const there = new Set(now), list = all.filter(o => there.has(kindOf[o.id!]) && (world.enriched || o.id! < early)); if (solid.length) void sorted(list); else solid = list; } return solid; };
  // where it all stands is sorted beforehand, or whoever rides just then would have to wait for it
  const sorted = async (list: Solid[]) => { const { chores } = world, it = hazardsInPieces(list); for (let r = it.next(); !r.done; r = it.next()) if (chores.over) await chores.turn(); solid = list; };
  const made = createGame({ canvas, ui, audio, input, model, store, mobile, nearby: await phone }); if (failed) return; size(); const fps = engine.quality.lite ? saved.pace[g.gl ? 'gl' : 'gpu']?.fps ?? 0 : 0; host.refresh(fps === 45 ? 90 : fps === 40 ? 120 : 0); made.enter({ engine, stage, track, get obstacles() { return obstacles(); } }, invited);
  gaps.sort((a, b) => a - b); if (gaps.length > 40) engine.tune({ screen: gaps[Math.floor(gaps.length * 0.25)] });                          // while loading the screen showed how fast it is
  game = made; canvas.classList.add('on'); if (query.has('light')) ui.toast('The memory was full: a part of the land is missing. Settings, Picture brings it back.'); if (host.app) void audio.unlock();                          // in the app nobody has to touch the page before it may sound
  if (test) Object.assign(window, { duskline: { game, engine, model, ui, input, audio, host, track, stage, get obstacles() { return obstacles(); }, size } });
}
load().catch(async e => {
  console.error(e); if (failed) return; const why = await rescue.why(e); if (failed) return; if (test) Object.assign(window, { dusklineFailed: String(e?.stack ?? e) });
  const newer: [string, () => void] | undefined = host.app ? ['Update the web view', () => host.store()] : undefined;
  if (why === 'nothing') stop('', e.message === 'adapter' && !host.app ? 'This browser knows WebGPU but found no graphics card it can use. Update the browser and the graphics driver, or turn on hardware acceleration in its settings.'
    : isSecureContext ? '' : 'This page came without https, and then browsers do not let it use the graphics card. Open the same address with https:// in front.', newer);
  else if (why === 'driver') stop('', `Its graphics driver stumbled over the picture. ${host.app ? 'A newer web view may help.' : 'Update the browser, or try another one.'} This is what it said: ${inShort(e)}${host.app ? ` (Duskline ${host.version})` : ''}`, newer);
  else stop('The coast did not load', host.app ? 'A part of the game could not be read.' : 'Part of the game could not be fetched. Check the connection.', restart);
});
