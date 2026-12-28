/** A WebGL 2 context that draws nothing but remembers what it was asked. With it and the real files the whole engine runs in Node, in the way it draws on phones without WebGPU. */
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { join } from 'node:path';
import { type Engine, createEngine } from '../../src/engine/engine.ts';
import { createGl } from '../../src/engine/gl/device.ts';
import type { Gpu } from '../../src/engine/gpu.ts';
import { qualityFor } from '../../src/engine/quality.ts';
import { createTrack } from '../../src/game/track.ts';
import type { CameraPose, Track, TrackData } from '../../src/game/types.ts';

export const assets = join(import.meta.dirname, '../../public/assets');
export interface FakeGl { gl: WebGL2RenderingContext; /** Draws that read a texture into which they draw, whatever the level: Android's web view refuses them. */ loops: number; /** Textures that were deleted while they hung in a frame that stays: the next one gets their number, and Android 14 goes on reading the old one. */ left: number; /** How often somebody has asked for some levels of a texture only: the driver of Android 14 does not listen when a shader fetches single texels. */ shifted: number; /** How often each function was called. */ calls: Map<string, number>; /** Everything since `log` was emptied, while `loud`. */ log: [string, unknown[]][]; loud: boolean; /** The number of the first instance that the program in use held for each draw, while `loud`. */ drawn: number[]; shaders: { code: string }[]; /** The driver refuses programs with such text. */ broken: RegExp | null; made: number; reset(): void; sum(): number }
export const ALL_EXTENSIONS = ['EXT_color_buffer_float', 'EXT_color_buffer_half_float', 'EXT_clip_control', 'EXT_texture_filter_anisotropic', 'KHR_parallel_shader_compile', 'WEBGL_lose_context'];

export function fakeGl(extensions: readonly string[] = ALL_EXTENSIONS): FakeGl {
  const numbers = new Map<string, number>([['TEXTURE0', 0x84c0], ['COLOR_BUFFER_BIT', 0x4000], ['DEPTH_BUFFER_BIT', 0x100], ['NONE', 0], ['ZERO', 0], ['ONE', 1], ['NO_ERROR', 0]]), functions = new Map<string, unknown>(); let next = 0x10000;
  const number = (k: string) => { let n = numbers.get(k); if (n === undefined) numbers.set(k, n = next++); return n; }, f: FakeGl = { gl: null!, loops: 0, left: 0, shifted: 0, calls: new Map(), log: [], loud: false, drawn: [], shaders: [], broken: null, made: 0, reset() { f.calls.clear(); f.log.length = f.drawn.length = 0; f.made = 0; }, sum: () => [...f.calls.values()].reduce((a, b) => a + b, 0) };
  let now: { uints?: Map<string, number>; units?: Map<string, number> } | null = null;                         // the program in use: each one keeps its uniforms while others draw
  const hung = new Set<{ of?: Map<number, unknown> }>(), units: Map<number, unknown>[] = Array.from({ length: 32 }, () => new Map()), frames = { draw: null as { of?: Map<number, unknown> } | null, read: null as { of?: Map<number, unknown> } | null }; let unit = 0;
  /** What the strict checks of a phone would keep in mind. */
  const watch = (k: string, a: unknown[]): void => {
    if (k === 'texParameteri' && (a[1] === number('TEXTURE_BASE_LEVEL') || a[1] === number('TEXTURE_MAX_LEVEL'))) f.shifted++;
    if (k === 'activeTexture') unit = a[0] as number - number('TEXTURE0'); else if (k === 'bindTexture') units[unit].set(a[0] as number, a[1]); else if (k === 'uniform1i') (now!.units ??= new Map()).set((a[0] as { name: string }).name, a[1] as number);
    else if (k === 'bindFramebuffer') { if (a[0] !== number('READ_FRAMEBUFFER')) frames.draw = a[1] as typeof frames.draw; if (a[0] !== number('DRAW_FRAMEBUFFER')) frames.read = a[1] as typeof frames.read; }
    else if (k === 'framebufferTexture2D' || k === 'framebufferTextureLayer') { const into = a[0] === number('READ_FRAMEBUFFER') ? frames.read : frames.draw; if (into) hung.add(into); if (into) (into.of ??= new Map()).set(a[1] as number, k === 'framebufferTexture2D' ? a[3] : a[2]); }
    else if (k === 'deleteFramebuffer') hung.delete(a[0] as { of?: Map<number, unknown> }); else if (k === 'deleteTexture') { for (const x of hung) if (a[0] && [...x.of!.values()].includes(a[0])) f.left++; }
    else if (/^draw(Arrays|Elements)/.test(k) && frames.draw?.of) { const into = new Set(frames.draw.of.values()); if ([...now?.units?.values() ?? []].some(u => [...units[u].values()].some(t => t && into.has(t)))) f.loops++; }
  };
  const answer = (k: string, a: unknown[]): unknown => {
    watch(k, a);
    if (k === 'useProgram') now = a[0] as typeof now; else if (k === 'uniform1ui') (now!.uints ??= new Map()).set((a[0] as { name: string }).name, a[1] as number); else if (f.loud && /^draw(Arrays|Elements)/.test(k)) f.drawn.push(now?.uints?.get('naga_vs_first_instance') ?? 0);
    if (k === 'shaderSource') { (a[0] as { code: string }).code = a[1] as string; f.shaders.push(a[0] as { code: string }); return; }
    if (/^create/.test(k)) { f.made++; return { kind: k.slice(6) }; } if (k === 'fenceSync') return { kind: 'Sync' }; if (k === 'getUniformLocation') return { name: a[1] }; if (k === 'getUniformBlockIndex') return 0;
    if (k === 'getExtension') return extensions.includes(a[0] as string) ? wrap(`${a[0]}.`) : null; if (k === 'getParameter') return a[0] === number('RENDERER') ? 'made up' : 16;
    if (k === 'checkFramebufferStatus') return number('FRAMEBUFFER_COMPLETE'); if (k === 'clientWaitSync') return number('ALREADY_SIGNALED'); if (k === 'attachShader') { ((a[0] as { codes?: string[] }).codes ??= []).push((a[1] as { code: string }).code); return; } if (k === 'getProgramParameter') return a[1] !== number('LINK_STATUS') || !f.broken || !(a[0] as { codes: string[] }).codes.some(c => f.broken!.test(c)); if (k === 'getShaderParameter') return true; if (k === 'isContextLost') return false; if (k === 'getError') return 0; if (/InfoLog$/.test(k)) return '';
  };
  const wrap = (prefix: string) => new Proxy({}, { get(_, k) {
    if (typeof k !== 'string') return undefined; if (/^[A-Z][A-Z0-9_]*$/.test(k)) return number(k); const name = prefix + k; let fn = functions.get(name); if (!fn) functions.set(name, fn = (...a: unknown[]) => { f.calls.set(name, (f.calls.get(name) ?? 0) + 1); if (f.loud) f.log.push([name, a]); return answer(k, a); }); return fn;
  } });
  f.gl = wrap('') as WebGL2RenderingContext; return f;
}

/** The files as a page would fetch them, only some of the models. Pictures are not decoded: whatever they hold does not matter here. */
export function serve(models: readonly string[], /** Files that are not there. */ without: RegExp | null = null): () => void {
  const list: Record<string, number> = {}; for (const d of ['world', 'tex', 'gl', 'models']) for (const x of readdirSync(join(assets, d))) if (d !== 'models' || models.includes(x.replace('.glb', ''))) if (!without?.test(`${d}/${x}`)) list[`${d}/${x}`] = statSync(join(assets, d, x)).size;
  const was = { fetch: globalThis.fetch, bitmap: (globalThis as { createImageBitmap?: unknown }).createImageBitmap };
  globalThis.fetch = (async (u: string) => { const p = String(u).replace(/^.*?assets\//, ''); return p === 'manifest.json' ? new Response(JSON.stringify(list)) : p in list ? new Response(readFileSync(join(assets, p))) : new Response(null, { status: 404 }); }) as typeof fetch;
  (globalThis as { createImageBitmap?: unknown }).createImageBitmap = async (_: unknown, o?: { resizeWidth?: number; resizeHeight?: number }) => ({ width: o?.resizeWidth ?? 1024, height: o?.resizeHeight ?? 1024, close() { /* nothing to free */ } });
  return () => { globalThis.fetch = was.fetch; (globalThis as { createImageBitmap?: unknown }).createImageBitmap = was.bitmap; };
}
export const canServe = existsSync(join(assets, 'gl/naga.wasm')) && ['rider_a', 'rider_anim', 'board', 'wagon', 'van', 'pickup', 'grass', 'oak_a'].every(m => existsSync(join(assets, `models/${m}.glb`)));

/** From now on: the number of the first instance that every draw of a pass asked for, and the one that its program held, while `loud`. */
export function listen(f: FakeGl, device: GPUDevice): { asked: number[]; got: number[] } {
  const heard = { asked: [] as number[], got: [] as number[] }, enc = device.createCommandEncoder(), begin = enc.beginRenderPass, known = new Set<unknown>();
  const check = (from: number, draw: () => void) => { const n = f.drawn.length; draw(); if (f.drawn.length > n) { heard.asked.push(from); heard.got.push(f.drawn[n]); } };
  enc.beginRenderPass = d => {
    const p = begin(d); if (known.has(p)) return p; known.add(p); const { draw, drawIndexed } = p;
    return Object.assign(p, { draw: (n: number, many?: number, first?: number, from = 0) => check(from, () => draw(n, many, first, from)), drawIndexed: (n: number, many?: number, first?: number, base?: number, from = 0) => check(from, () => drawIndexed(n, many, first, base, from)) });
  };
  return heard;
}

export interface Bench { fake: FakeGl; engine: Engine; track: Track; errors: string[]; /** One picture from behind a place on the road. */ frame(s: number, cut?: boolean, dt?: number): void }
/** `prepare` gets hold of the device before the engine does. */
export async function bench(models: readonly string[], extensions?: readonly string[], step = 2, broken: RegExp | null = null, prepare?: (g: Gpu) => void, without: RegExp | null = null): Promise<Bench> {
  const fake = Object.assign(fakeGl(extensions), { broken }), errors: string[] = [], canvas = { width: 1, height: 1, clientWidth: 1280, clientHeight: 720, getContext: () => fake.gl, addEventListener() { /* never lost */ } } as unknown as HTMLCanvasElement, done = serve(models, without); let track!: Track;
  try {
    const g = createGl(canvas, m => errors.push(m))!; prepare?.(g); const engine = await createEngine(g, canvas, './assets/', async f => (track = createTrack(await f.json<TrackData>('world/track.json'))), qualityFor('low', '', true), () => { /* no loading screen */ }, false, step); engine.resize(1280, 720); let time = 20;
    const frame = (s: number, cut = false, dt = 1 / 60) => { const a = track.at(s - 5), b = track.at(s + 14), h = track.at(s), camera: CameraPose = { x: a.x, y: a.y + 1.9, z: a.z, tx: b.x, ty: b.y + 0.9, tz: b.z, roll: 0, fov: 0.95, focus: 6, aperture: 0 }; time += dt; engine.shared.scene.begin(); engine.glows.begin(); engine.render({ time, dt, camera, speed: 0.6, hero: [h.x, h.y, h.z], fade: 1, cut, motionBlur: 0 }); };
    return { fake, engine, track, errors, frame };
  } finally { done(); }
}
