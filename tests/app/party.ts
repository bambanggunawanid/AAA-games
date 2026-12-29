/** Several whole games (src/app/game.ts with everything below it) in one process and one simulated time, without picture and sound. */
import { vi } from 'vitest';
import { createHazards } from '../../src/game/obstacles.ts';
import { createMemoryHub } from '../../src/net/transport-local.ts';
import { browserEnv } from '../../src/net/env.ts';
import { qualityFor } from '../../src/engine/quality.ts';
import type { UiModel } from '../../src/ui/types.ts';
import { createDriver, DECENT, EXPERT } from '../game/drivers.ts';
import { made, madeGround, real, realGround, realThings } from '../game/world.ts';
import { prng } from '../net/sim.ts';
import { carShapes } from '../game/steel.ts';

export const track = real ?? made, ground = realGround ?? madeGround;
export const page = { reloads: 0, href: 'https://ride.example/', hidden: false, matches: false };
export function globals(): void {
  vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'setInterval', 'clearInterval', 'performance', 'Date'] }); vi.setSystemTime(1_800_000_000_000);
  const kept: Record<string, string> = {}, g = globalThis as any;
  g.window = globalThis; vi.stubGlobal('localStorage', { getItem: (k: string) => kept[k] ?? null, setItem: (k: string, v: string) => { kept[k] = v; } });
  vi.stubGlobal('document', { querySelector: () => null, hidden: false, addEventListener() {}, removeEventListener() {}, documentElement: {}, fullscreenElement: null });
  vi.stubGlobal('location', { get href() { return page.href; }, get origin() { return new URL(page.href).origin; }, get pathname() { return new URL(page.href).pathname; }, protocol: 'https:', reload: () => { page.reloads++; } });
  vi.stubGlobal('history', { replaceState: (_: unknown, __: string, u: URL) => { page.href = String(u); } }); vi.stubGlobal('matchMedia', () => ({ matches: page.matches })); vi.stubGlobal('innerWidth', 1280); vi.stubGlobal('innerHeight', 720);
}
export interface Player { name: string; game: any; model: UiModel; said: string[]; cues: string[]; input: any; driver: ((s: any, clock: number) => any) | null; saved: any; frame(): void; stage: any; engine: any; line: any }
export async function party(o: { latency?: number; seed?: number; nearby?: (name: string) => any } = {}) {
  const shapes = await carShapes(); const { createGame } = await import('../../src/app/game.ts'), { openStore } = await import('../../src/app/store.ts'), random = prng(o.seed ?? 3), env = { ...browserEnv, random }, hub = createMemoryHub({ env, latency: o.latency ?? 25, jitter: 5 });
  const players: Player[] = [], t0 = performance.now(), stamp = () => `${((performance.now() - t0) / 1000).toFixed(2)}`;
  function player(name: string, k = DECENT, look: object = {}): Player {
    const said: string[] = [], cues: string[] = [], line = hub.transport(env), store = openStore(), saved = store.data; saved.name = name; saved.look = { ...saved.look, who: 0, gear: 0, ...look };
    const model = { screen: 'title', app: false, loading: { progress: 1, label: '' }, unsupported: { title: '', text: '' }, canPlayOnline: true, onlineNote: '', name, look: saved.look, settings: { ...saved.settings }, best: { ...saved.best },
      hud: { visible: false, speed: 0, clockMs: 0, score: 0, place: 0, of: 0, road: new Float32Array(0), roadHeat: new Float32Array(0), progress: 0, others: [], section: '', slide: 0, tuck: 0, draft: 0, hint: '', recording: false, tags: [], fight: null, lamp: null },
      lobby: null, results: null, fastest: [], crash: null, paused: false, mode: 0, time: 0, unlocks: saved.unlocks, rooms: { list: [], busy: false }, touch: false, lite: true, plain: false, stats: '' } as unknown as UiModel;
    const commands: string[] = [], input = { controls: { steer: 0, tuck: false, brake: false, slide: false, skill: false, shove: false, fire: false }, device: 'touch', active: false, update: () => commands.splice(0), touch() {}, rumble(...a: number[]) { cues.push(`${stamp()} rumble ${a.map(x => +x.toFixed(2)).join(' ')}`); }, release() {}, dispose() {}, press: (c: string) => commands.push(c) };
    const nearby = o.nearby ? o.nearby(name) : { transport: line, model: { wifi: true, rooms: [], looking: false, note: '', server: '', answers: null }, phone: null, server: () => '', to: async () => {}, code: () => 'here', link: (r: string) => `http://x/?room=${r}`, leave() {}, keep() {}, back: () => null, step() {}, look() {}, share() {}, times: async () => { throw new Error('no list'); } };
    const quality = qualityFor('low', '', true), engine: any = { late: [], shapes, enriched: true, night: false, struggling: false, step: 1, loaded: quality, quality, g: { adapter: '' }, shared: { land: { height: ground.height, info: { shots: undefined, gulls: [] } }, need: () => true }, render(f: any) { engine.last = f; engine.pictures = (engine.pictures ?? 0) + 1; }, setQuality(q: any) { engine.quality = q; }, tune() {}, enrich: async () => {}, chores: { waiting: false, also: (ms: number, f: (ms: number) => boolean) => f(ms) }, project: () => ({ visible: false, x: 0, y: 0, dist: 0 }), edges(l: Float32Array) { engine.rim = [...l]; engine.rims = (engine.rims ?? 0) + 1; }, stats: () => '' };
    const stage: any = { riders: { prepare: () => false, figure: () => null, jump() {} }, happened(e: any) { stage.events?.push({ ...e }); }, draw(c: any) { stage.cast = c; }, cut() {}, clear() { stage.cleared = (stage.cleared ?? 0) + 1; }, aim() {}, fireworks(n: number) { cues.push(`${stamp()} fireworks ${n}`); }, heard: { bursts: [], drones: [], planes: [], burners: [], ufo: null } };
    const ui = { flash: (a: string, b = '') => { said.push(`${stamp()} [${a}${b ? ` | ${b}` : ''}]`); }, toast: (t: string) => { said.push(`${stamp()} (${t})`); }, count() {}, render() {}, dispose() {} };
    const audio = { muted: false, cue: (c: string) => { cues.push(`${stamp()} ${c}`); }, music(s: string) { cues.push(`${stamp()} music ${s}`); }, volumes() {}, update() { engine.told = (engine.told ?? 0) + 1; }, mute() {}, unlock: async () => {}, allow() {}, dispose() {} };
    const game = createGame({ canvas: { width: 1920, height: 864 } as any, ui, audio: audio as any, input: input as any, model, store, mobile: true, nearby: nearby as any }); game.enter({ engine, stage, track, obstacles: realThings } as any, '');
    const drive = createDriver(track, k, name.length * 7 + name.charCodeAt(0)), p: Player = { name, game, model, said, cues, input, driver: drive, saved, stage, engine, line, frame() {
      const s = game.state.ride; if (s && p.driver && model.screen === 'ride') Object.assign(input.controls, { skill: false, shove: false, fire: false }, p.driver(s, game.state.clock)); game.step(performance.now(), 1 / 60); game.paint();
    } }; players.push(p); return p;
  }
  /** Seconds of simulated time at 60 pictures a second; `each` may end it early. */
  async function run(seconds: number, each?: () => boolean | void): Promise<number> { for (let i = 0; i < Math.round(seconds * 60); i++) { await vi.advanceTimersByTimeAsync(i % 3 ? 17 : 16); for (const p of players) p.frame(); if (each?.()) return i / 60; } return seconds; }
  return { players, player, run, hub, stamp, EXPERT, DECENT };
}
