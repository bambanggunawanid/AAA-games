/** Opens the page: interface first, then the graphics card, then the world, then the game loop. */
import './app/app.css';
import { createAudio } from './audio/index.ts';
import { createGame, type Game } from './app/game.ts';
import { createStage } from './app/stage.ts';
import { openStore } from './app/store.ts';
import { createEngine, type Engine } from './engine/engine.ts';
import { createGpu, type Gpu, Unsupported } from './engine/gpu.ts';
import { qualityFor } from './engine/quality.ts';
import { createInput } from './game/input.ts';
import type { Solid } from './game/obstacles.ts';
import { createTrack } from './game/track.ts';
import type { Track, TrackData } from './game/types.ts';
import { cleanRoomCode } from './net/index.ts';
import { createUi } from './ui/index.ts';
import type { UiActions, UiModel } from './ui/types.ts';

const BASE = './assets/', query = new URLSearchParams(location.search), test = query.has('test');
const canvas = document.getElementById('view') as HTMLCanvasElement, store = openStore(), saved = store.data;
const mobile = /android|iphone|ipad|mobile/i.test(navigator.userAgent) || (navigator.maxTouchPoints > 1 && matchMedia('(pointer: coarse)').matches);
const none = new Float32Array(0);
const model: UiModel = {
  screen: 'loading', loading: { progress: 0, label: '' }, unsupported: { title: '', text: '' }, canPlayOnline: true, onlineNote: '', name: saved.name, look: saved.look, settings: { ...saved.settings }, best: { ...saved.best },
  hud: { visible: false, speed: 0, clockMs: 0, score: 0, place: 0, of: 0, road: none, roadHeat: none, progress: 0, others: [], section: '', slide: 0, tuck: 0, draft: 0, hint: '', recording: false, tags: [], fight: null, lamp: null },
  lobby: null, results: null, fastest: [], crash: null, paused: false, mode: 0, time: 0, unlocks: saved.unlocks, rooms: { list: [], busy: false }, touch: mobile, lite: false, plain: false, stats: '',
};
let game: Game | null = null, engine: Engine | null = null, failed = false;
const actions = new Proxy({} as UiActions, { get: (_, key: keyof UiActions) => (...a: unknown[]) => (game?.actions[key] as ((...x: unknown[]) => void) | undefined)?.(...a) });
const ui = createUi(document.getElementById('ui')!, actions), audio = createAudio(`${BASE}audio/`), input = createInput(window, undefined, mobile ? 'touch' : 'keys'); input.active = false;

const stop = (title: string, text: string) => { failed = true; model.unsupported = { title, text }; model.screen = 'unsupported'; canvas.classList.remove('on'); game = null; };
const invited = cleanRoomCode(query.get('room') ?? location.hash.slice(1));
for (const e of ['pointerdown', 'keydown'] as const) addEventListener(e, () => void audio.unlock(), { capture: true, passive: true });
document.addEventListener('visibilitychange', () => { if (document.hidden) game?.hidden(); });
addEventListener('keydown', e => { if (e.key.toLowerCase() === 'f' && !e.ctrlKey && !e.metaKey && !e.altKey && !/^(INPUT|TEXTAREA)$/.test((e.target as HTMLElement)?.tagName ?? '')) game?.actions.fullscreen(); const n = '1234'.indexOf(e.key); if (n >= 0 && e.key && !/^INPUT$/.test((e.target as HTMLElement)?.tagName ?? '')) game?.actions.emote(n); });
let still = 0; addEventListener('pointermove', () => { still = 0; document.body.classList.remove('riding'); });

function size(): void { const k = Math.min(devicePixelRatio || 1, 2); engine?.resize(Math.round(innerWidth * k), Math.round(innerHeight * k)); }
let last = performance.now(), screen = ''; const gaps: number[] = [];
function show(): void { if (model.screen !== screen) { screen = model.screen; document.body.dataset.screen = screen; } ui.render(model); }
function loop(t: number): void {
  requestAnimationFrame(loop); const dt = Math.max(0, (t - last) / 1000); last = t; if (!game && dt > 0 && gaps.length < 600) gaps.push(dt * 1000);
  if (game && engine && !test) { size(); game.step(t, dt); game.paint(); still += dt; if (still > 1.6 && model.screen === 'ride' && !model.paused) document.body.classList.add('riding'); else if (model.screen !== 'ride' || model.paused) document.body.classList.remove('riding'); }
  show();
}
requestAnimationFrame(loop);

/** Phones lose their graphics card now and then, most of all in the background, and nothing of it can be brought back. So the page starts again by itself, though not over and over. */
function again(): boolean {
  let last = 0; try { last = Number(sessionStorage.getItem('duskline.again')); sessionStorage.setItem('duskline.again', String(Date.now())); } catch { return false; } if (!mobile || Date.now() - last < 60000) return false;
  failed = true; game = null; const go = () => { if (!document.hidden) location.reload(); }; document.addEventListener('visibilitychange', go); setTimeout(go, 400); return true;
}
/** WebGPU is young on phones. Where it has failed, WebGL draws from the next start on, until the browser is another one. True if the page is on its way there. */
let card: Gpu | null = null; const other = (): boolean => { if (!mobile || card?.gl) return false; saved.webgl = navigator.userAgent; store.save(); return again(); };
async function load(): Promise<void> {
  const g = card = await createGpu((m, full) => {
    console.error('GPU:', m); if (failed) return; if (!full) { if (!game) other(); return; }
    // too little memory: remember the lightest picture, so that a reload has a better chance
    const light = saved.settings.quality === 'low'; saved.settings.quality = 'low'; store.save(); stop('Not enough graphics memory', light ? 'This device cannot hold the whole coast. Close other tabs and reload the page to try again.' : 'Reload the page: the game then starts with the lightest picture.');
  }, undefined, { canvas, force: query.has('gl') || (mobile && saved.webgl === navigator.userAgent), plain: query.get('gl') === 'plain' });
  void g.lost.then(i => { if (i.reason !== 'destroyed' && !failed && !other() && !again()) stop('The picture is gone', 'The graphics card stopped answering. Reload the page to ride on.'); });
  let track!: Track; const quality = g.gl ? qualityFor('low', '', mobile) : qualityFor(saved.settings.quality === 'auto' && saved.light ? 'low' : saved.settings.quality, g.adapter, mobile); if (test) { quality.name = 'fixed'; quality.shadow = Number(query.get('shadow') ?? 1024); quality.scale = Number(query.get('scale') ?? 1); }
  engine = await createEngine(g, canvas, query.get('base') ?? BASE, async f => (track = createTrack(await f.json<TrackData>('world/track.json'))), quality, (p, label) => { model.loading = { progress: p, label }; }, test, saved.step);
  const stage = createStage(engine), world = engine, all = world.solids, kindOf = world.placed.flatMap(f => f.type.map(t => f.types[t])), early = world.placed[0].count;
  /** Only what is in the picture is solid. The list is made anew when more of the land has arrived. */
  let names: readonly string[] = [], solid: Solid[] = []; const obstacles = () => { const now = world.shared.scene.instances.names; if (now !== names) { names = now; const there = new Set(now); solid = all.filter(o => there.has(kindOf[o.id!]) && (world.enriched || o.id! < early)); } return solid; };
  const made = createGame({ canvas, ui, audio, input, model, store, mobile }); if (failed) return; size(); made.enter({ engine, stage, track, get obstacles() { return obstacles(); } }, invited);
  gaps.sort((a, b) => a - b); if (gaps.length > 40) engine.tune({ screen: gaps[Math.floor(gaps.length * 0.25)] });                          // while loading the screen showed how fast it is
  game = made; canvas.classList.add('on');
  if (test) Object.assign(window, { duskline: { game, engine, model, ui, input, track, stage, get obstacles() { return obstacles(); }, size } });
}
load().catch(e => {
  console.error(e); if (failed) return; const drawing = /^(Error: )?(shader|WebGL)|GPU|pipeline/i.test(String(e)); if (drawing && other()) return; if (test) Object.assign(window, { dusklineFailed: String(e?.stack ?? e) });
  if (e instanceof Unsupported) stop('', e.message === 'adapter' ? 'This browser knows WebGPU but found no graphics card it can use. Update the browser and the graphics driver, or turn on hardware acceleration in its settings.'
    : isSecureContext ? '' : 'This page came without https, and then browsers do not let it use the graphics card. Open the same address with https:// in front.');
  else if (drawing) stop('', 'Its graphics driver stumbled over the picture. Update the browser, or try another one.');
  else stop('The coast did not load', 'Part of the game could not be fetched. Check the connection and reload the page.');
});
