/** The speed test (bench.ts) in a real page: it stands between the game and the engine while it runs, and knows what the browser tells about the phone. */
import type { Engine } from '../engine/engine.ts';
import { createBench, type Bench, type Facts, type Hints, STEP, systemOf } from './bench.ts';
import { createCard } from './card.ts';
import type { Stage } from './stage.ts';

export interface Trial extends Bench { /** Everything is again as it was. */ end(): void }
/** From now on pictures are drawn when and as the test wants them. */
export function createTrial(engine: Engine, stage: Stage): Trial {
  const card = createCard(engine.g), before = { step: engine.step, scale: engine.scale }, { render } = engine, { draw } = stage, { port1, port2 } = new MessageChannel(), waiting: (() => void)[] = []; let all = false, idle = false; const there = () => { all = true; }; void engine.enrich().then(there, there);
  // a message to oneself arrives when the browser is through with this refresh: after interface, layout and painting
  port1.onmessage = () => { for (const f of waiting.splice(0)) f(); };
  const bench = createBench({ now: () => performance.now(), card, after(then) { waiting.push(then); port2.postMessage(0); }, change(s) { engine.without = s.out; engine.fix({ step: STEP, scale: Math.sqrt(s.pixels) }); }, ready: () => all || !engine.quality.whole }), { turn } = bench;
  // while the card is busy with a row nothing else is painted
  stage.draw = c => { if (idle) return; bench.mark(); draw(c); bench.mark(); }; engine.render = f => { if (!idle) bench.draw(() => render(f)); };
  const trial = Object.assign(bench, { turn() { const go = turn(); idle = !go; return go; }, end() { stage.draw = draw; engine.render = render; engine.without = null; engine.fix(before); engine.fix(null); card.free(); port1.close(); waiting.length = 0; } });
  Object.assign((globalThis as { duskline?: object }).duskline ?? {}, { trial }); return trial;                 // tools/speed.mjs looks at the single times (?test, main.ts)
}

/** What of a card's extras matters to this game, by the names that WebGL and WebGPU have for them. */
const EXTRAS: readonly [name: string, gl: string, gpu: string][] = [
  ['clock', 'EXT_disjoint_timer_query_webgl2', 'timestamp-query'], ['clip control', 'EXT_clip_control', ''], ['small floats', 'EXT_color_buffer_float', 'rg11b10ufloat-renderable'], ['ASTC', 'WEBGL_compressed_texture_astc', 'texture-compression-astc'], ['ETC2', 'WEBGL_compressed_texture_etc', 'texture-compression-etc2'],
  ['BC7', 'EXT_texture_compression_bptc', 'texture-compression-bc'], ['slanted views', 'EXT_texture_filter_anisotropic', ''], ['shaders on the side', 'KHR_parallel_shader_compile', ''], ['many draws at once', 'WEBGL_multi_draw', ''],
];
/** The phone as its browser describes it, but for the size of the pictures. Best asked early: some browsers take their time with the version of Android. */
export async function phoneFacts(engine: Engine, version: string): Promise<Omit<Facts, 'drawn'>> {
  const { g } = engine, gl = g.gl?.gl, was = `detail ${engine.step + 1}, ${Math.round(engine.scale * 100)} %`, own: ReadonlySet<string> = new Set(gl ? gl.getSupportedExtensions() ?? [] : [...g.device.features]), all = EXTRAS.filter(e => e[gl ? 1 : 2]), there = (e: typeof EXTRAS[number]) => own.has(e[gl ? 1 : 2]);
  const nav = navigator as Navigator & { deviceMemory?: number; userAgentData?: { getHighEntropyValues(what: string[]): Promise<Hints> } }, hints = await nav.userAgentData?.getHighEntropyValues(['platformVersion']).catch(() => undefined), k = devicePixelRatio || 1;
  return {
    version, chip: g.adapter, way: gl ? 'WebGL 2' : 'WebGPU', has: all.filter(there).map(e => e[0]), lacks: all.filter(e => !there(e) && e[0] !== 'BC7').map(e => e[0]), system: systemOf(navigator.userAgent, hints), cores: navigator.hardwareConcurrency || 0, memory: nav.deviceMemory ?? 0,
    screen: [Math.round(screen.width * k), Math.round(screen.height * k)], quality: engine.quality.name, was: engine.quality.lite ? was : '',
  };
}
