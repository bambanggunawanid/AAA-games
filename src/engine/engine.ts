/** The renderer: owns the targets and runs the passes of a frame in order. */
import type { Track, CameraPose } from '../game/types.ts';
import { type Solid, collectObstacles } from '../game/obstacles.ts';
import { type Shapes, boxShapes, readNature, readShapes } from '../game/shapes.ts';
import { type Gpu, type ScreenPass, T, U, bind, buffer, dataTexture, generateMips, layout, screenPass, screenPassLater, shadersReady, target, write } from './gpu.ts';
import { type Files, decodePng, openFiles, plainBytes } from './files.ts';
import { computeSky, halves, openSky, SKY_H, SKY_W, type SkyData, skyInPieces } from './atmosphere.ts';
import { EVENING, MOON, NIGHT, SUN, dusk } from './evening.ts';
import { F, FRAME_FLOATS, MAX_LAMPS, MAX_SPOTS } from './wgsl/common.ts';
import { DEPTH, G_FORMATS } from './wgsl/gbuffer.ts';
import { LIGHT, PANORAMA } from './wgsl/light.ts';
import { AO, AO_BLUR, BLUR, BOUNCE_BLUR, DOWN, FINAL, TEMPORAL, TILE_MAX, TILE_NEAR, UP, VOLUME } from './wgsl/post.ts';
import { type Land, loadLand } from './land.ts';
import { type Terrain, createTerrain } from './terrain.ts';
import { type Road, createRoad } from './road.ts';
import { type Rings, createRings } from './rings.ts';
import { type Library, createLibrary, modelPath } from './models.ts';
import { CASCADES, type InstanceFile, type Scene, createScene, joinInstances, loadInstances } from './scene.ts';
import { textureBank } from './textures.ts';
import { createOcean } from './ocean.ts';
import { type Glows, createGlows } from './glow.ts';
import { createGrass } from './grass.ts';
import { type Parts, without } from './without.ts';
import { createAir } from './air.ts';
import { createLite, type Lite } from './lite.ts';
import { type Chores, createChores } from './chores.ts';
import { type Surface, createSurface, litGroups, noisePicture, patch } from './surface.ts';
import { type Effects, createEffects, createGlass, createWires } from './extras.ts';
import { CANVAS, GOOD, LEAST, type Quality, STEPS } from './quality.ts';
import { packerOf } from './gl/pack.ts';
import { type Mode, createPacer, jitterSteps } from './pace.ts';
import { type Found, createRhythm } from './rhythm.ts';
import { createSpots } from './spots.ts';
import { type Sight, createSight, readSight, sumOf } from './sight.ts';
import { type Shade, createFooting, createShade, fitBoxes, openPages } from './shade.ts';
import { type Mat4, type V3, clamp, frustumPlanes, m4, v3 } from './math.ts';

export { SUN };
const SHADOW_FORMAT: GPUTextureFormat = 'depth32float', NEAR_PLANE = 0.08, /** Mip levels finer than one picture alone could bear. */ FINER = 0.5, BOX = 900, METER = 512 * 64;

/** Something that adds its own draws to the frame (grass, water, particles). */
export interface Layer {
  compute?(enc: GPUCommandEncoder, c: FrameContext): void;
  opaque?(p: GPURenderPassEncoder, c: FrameContext): void;
  shadow?(p: GPURenderPassEncoder, cascade: number, c: FrameContext): void;
  forward?(p: GPURenderPassEncoder, c: FrameContext): void;
  /** Drawn last, with depth only to read. */
  over?(p: GPURenderPassEncoder, c: FrameContext): void;
  resize?(c: Shared): void;
}
export interface FrameContext { time: number; dt: number; eye: V3; planes: Float32Array; viewProj: Mat4; speed: number; frame: number; frameGroup: GPUBindGroup; quality: Quality ; /** Group 0 while surfaces are lit and blended. */ litGroup: GPUBindGroup; night: boolean; /** Shadow boxes, and which of them are drawn this time. */ boxes: readonly Mat4[]; active: readonly boolean[]; /** Which of `targets.hist` holds the picture before this one. */ last: number }
/** What layers may bind. Size-dependent textures change on resize. */
export interface Shared {
  g: Gpu; surface: Surface; files: Files; frameLayout: GPUBindGroupLayout; viewLayout: GPUBindGroupLayout; terrain: Terrain; land: Land; lib: Library; scene: Scene; sky: SkyData; quality: Quality; track: Track;
  /** Two of the maps as they came, RGBA, where JavaScript has to read them (gl/grass.ts). */ maps: { control: Uint8Array; light: Uint8Array } | null;
  tex: { skyLut: GPUTexture; clouds: GPUTexture; pano: GPUTexture; sunvis: GPUTexture; light: GPUTexture; control: GPUTexture; shadow: GPUTexture; shadowSampler: GPUSampler; tilesA: GPUTexture; tilesN: GPUTexture };
  targets: { depth: GPUTexture; vol: GPUTexture; hdrFormat: GPUTextureFormat; /** Depth of the finished surfaces, to read while more is drawn over them (one pixel if quality.mirror is 0), and the last two pictures. */ behind: GPUTexture; hist: GPUTexture[] };
  /** Baked shadows of what stands still: the light way, where their files are there. */ shade: Shade | null;
  /** Asks for a model file that is not loaded at the start (characters, gear); true once it is there. */
  need(file: string): boolean;
  /** What can be seen from where the lens is; null without that file. */
  sight: Sight | null;
}
export interface FrameInput { time: number; dt: number; camera: CameraPose; speed: number; hero: V3; fade: number; cut: boolean; motionBlur: number; exposure?: number }

/** More of the land: placed models, lamps that burn at night, groups of people. */
export type LateFile = import('./scene.ts').InstanceFile & { lamps?: number[][]; clusters?: { s: number; x: number; y: number; z: number; n: number }[] };

export interface Engine {
  shared: Shared; road: Road; effects: Effects; glows: Glows; layers: Layer[]; g: Gpu;
  /** The ground of the light way, painted once. */ readonly rings: Rings | null;
  readonly quality: Quality; setQuality(q: Quality): void;
  /** What the player wants: how many pixels are drawn (the others are rebuilt from earlier pictures), how crisp the picture is, and the frames a second to aim for. */
  tune(o: { upscaling?: Mode; sharpness?: number; smooth?: number; /** Time between two refreshes of the screen, in ms. */ screen?: number }): void;
  /** Too slow even at the smallest resolution this quality allows. */
  readonly struggling: boolean;
  /** The quality it was loaded with; finer textures and terrain only come with a reload. */
  readonly loaded: Quality;
  /** Where the light way has settled, 0..3; a good start for the next visit. */
  readonly step: number;
  /** All of that: how often a picture is drawn, how many pixels, which step. Null in the full way, and before there was time to find out. */
  readonly found: Found | null;
  /** Refreshes a second with which the screen could show more pictures than now, evenly; 0 when it is good as it is. */
  readonly faster: number;
  /** The screen refreshes: is it time for a picture? To be asked first thing at every refresh, `t` as the browser says it. The full way always draws, the light way leaves some out, evenly. */
  due(t: number): boolean;
  /** Night instead of the golden hour. The moon stands where the sun stood, so everything baked stays true. */
  night: boolean;
  /** What burns near the camera this frame: twelve numbers a lamp, see `lamps` in wgsl/common.ts. The nearest come first. */
  lamps(list: Float32Array, count: number): void;
  /** Fetches houses, trees, people and whatever else enriches the land, and puts it in place. Call once the title is up. */
  enrich(): Promise<void>;
  /** Lamps, groups of people and more things beside the road, known from the start. */
  readonly late: readonly LateFile[];
  /** Everything that stands still, in the order in which things are numbered: riders can run into all of it from the start. */
  readonly placed: readonly InstanceFile[]; /** What of all that a rider can run into. It is always drawn where its model is there. */ readonly solids: readonly Solid[];
  /** Somebody is riding: what is still being loaded gets little time in every picture, and none of it is noticed. Else as much as there is. */
  riding: boolean;
  /** For whoever has a lot to do while the game runs. */ readonly chores: Chores;
  /** The later lists are in the picture now. */
  readonly enriched: boolean;
  /** What cars are like for whoever runs into them, or plain boxes when that file did not arrive. */
  readonly shapes: Shapes;
  resize(width: number, height: number): void;
  render(f: FrameInput): void;
  /** For the speed test (src/app/bench.ts): what is left out of the picture, null for nothing. */ without: Parts | null;
  /** Draws with this step of the light way and this share of each side, and the controller keeps still. null: it goes on with what it had. */ fix(at: { step: number; scale: number } | null): void;
  /** Share of each side that is drawn just now, of the most that this step draws here; and the size of that. */ readonly scale: number; readonly drawn: readonly [number, number];
  /** The light way goes on from here, as the speed test has found it. */ begin(at: Found): void;
  /** The last picture as raw RGBA, for tests and stills. */
  capture(): Promise<{ w: number; h: number; data: Uint8ClampedArray }>;
  /** Exposure as it would be after looking at the last picture for a while. For stills, which have no time to adapt. */
  settle(): Promise<number>;
  project(p: V3): { x: number; y: number; visible: boolean; dist: number };
  /** The dark edges for the numbers of a ride and the red one after a hit: sixteen numbers of ui/edges.ts for the last pass of the light way. The full way leaves them to the page. */
  edges(list: Float32Array): void;
  stats(): string; destroy(): void;
}

/** Which model files are fetched when: before the title, while it is up, and after that whatever else a ride can need. Every file is in one of the lists. */
export const FIRST: readonly string[] = ['rider_a', 'rider_b', 'rider_anim', 'board', 'wagon', 'van', 'pickup', 'oak_a', 'oak_b', 'oak_c', 'cypress_a', 'cypress_b', 'shrubs', 'grass', 'rocks', 'seastacks', 'props', 'bridge', 'arch', 'village', 'gull'];
export const LATER: readonly string[] = ['crowd', 'street', 'places', 'trees2', 'nature', 'event', 'animals'];
export const ANYTIME: readonly string[] = ['gear', 'hover', 'alien_a', 'alien_b', 'ufo', 'rider_c', 'rider_d', 'rider_e', 'rider_f'];

export async function createEngine(g: Gpu, canvas: HTMLCanvasElement, base: string, track: Track | ((f: Files) => Promise<Track>), quality: Quality, progress: (p: number, label: string) => void, offscreen = false, start: number | Found = 1): Promise<Engine> {
  const files = await openFiles(base); if (g.gl) await g.gl.open(await plainBytes(files, 'gl/naga', 'wasm'));                                     // without WebGPU the shaders are translated first
  const chores = createChores();
  const bank = textureBank(g), lib = createLibrary(g, files, bank, chores), dev = g.device; let q = quality;
  const lite = q.lite, { gl } = g; let coarser = 0; if (lite) g.patch = gl ? c => gl.patch(patch(c, baked), coarser) : c => patch(c, baked);
  /** Shadows of what stands still come from files (shade.ts); without them all things are drawn into the shadow maps. The files know the whole land, so they are of no use where a part of it is left out. */
  let baked = false; const sunlit = lite && q.whole && (files.has('world/shade-sun.bin') || files.has('world/shade-sun.json')) ? plainBytes(files, 'world/shade-sun', 'bin').then(openPages).catch(e => { console.warn('without baked shadows:', String(e)); return null; }) : null;
  progress(0, 'Looking at the map'); const tr = typeof track === 'function' ? await track(files) : track;
  const tick = setInterval(() => progress(files.progress() * 0.92, 'Fetching the coast'), 100); if (!q.whole) lib.spare = 0.15;
  /** `most`: longest side in pixels on the light way, which has little memory and cannot always compress; half of it where even that is too much. */
  const picture = async (path: string, most = 1024) => {
    const plain = { colorSpaceConversion: 'none', premultiplyAlpha: 'none' } as const, im = await createImageBitmap(new Blob([await files.bytes(path)]), plain), k = lite ? most * (q.whole ? 1 : 0.5) / Math.max(im.width, im.height) : 1; if (k >= 1) return im;
    const small = await createImageBitmap(im, { ...plain, resizeWidth: Math.round(im.width * k), resizeHeight: Math.round(im.height * k), resizeQuality: 'medium' }); im.close(); return small;
  };
  const png = async (path: string, format: GPUTextureFormat, bpp: number, mips = false) => {
    const d = await decodePng(await files.bytes(path)), px = d.ch === bpp ? d.data : expand(d.data as Uint8Array, d.ch, bpp), t = dev.createTexture({ label: path, size: [d.w, d.h], format, usage: T.sampled | T.copyDst | T.target, mipLevelCount: mips ? Math.floor(Math.log2(d.w)) + 1 : 1 });
    g.queue.writeTexture({ texture: t }, px.buffer as ArrayBuffer, { offset: px.byteOffset, bytesPerRow: d.w * bpp, rowsPerImage: d.h }, [d.w, d.h]); if (mips) generateMips(g, t); if (gl && bpp === 4) kept.set(path, px as Uint8Array); return t;
  }, kept = new Map<string, Uint8Array>();
  const optional = <A,>(p: Promise<A>, or: () => A) => p.catch(e => { console.warn('using a stand-in:', String(e)); return or(); });
  const TILES = ['drygrass', 'scrub', 'dirt', 'rock', 'sand', 'gravel', 'concrete'];
  const tiles = (s: string) => Promise.all(TILES.map(n => picture(`tex/${n}_${s}`, 512)));
  const flat = (r: number, gg: number, b: number, a = 255) => () => bank.solid(r, gg, b, a);
  /** Smaller pictures where the chip cannot compress them. `keep`: skeletons and motion are asked for by name later. */
  const half = gl && !packerOf(g).able() ? 0.5 : 1; if (gl) coarser = Math.log2(1024 / (half * q.maxTexture));          // WebGL that cannot pack them either is an old phone with little memory
  const how = (m: string) => { const person = /^(rider|alien)/.test(m); return { maxTexture: half * (g.pack ? q.maxTexture : Math.min(q.maxTexture, person ? 1024 : 512)), keep: person || m === 'gear' || m === 'hover' || m === 'event' || m === 'street', fine: lite && person ? /shirt|skin/ : undefined, cut: gl && !person ? half * q.maxTexture : undefined, shrink: lite }; };
  const skies = optional(files.bytes('world/sky.png').then(decodePng), () => null);
  if (lite) lib.coarse('world/coarse.png');
  const first = FIRST.map(m => optional(lib.add(m, how(m)), () => null));
  const bodies = optional(files.bytes('world/cars.png').then(decodePng).then(p => { const s = readShapes(p); if (!s) throw new Error('world/cars.png does not hold the shapes of the cars'); return s; }), boxShapes);
  const nature = optional(files.bytes('world/nature.png').then(decodePng).then(readNature), () => null);
  const seen = optional(files.bytes('world/sight.png').then(decodePng).then(readSight), () => null);
  const more = Promise.all(['dress', 'crowd'].map(async n => (files.has(`world/${n}.json`) ? files.json<LateFile>(`world/${n}.json`).catch(() => null) : null)));
  const [land, instances, control, light, sunvis, tA, tN, aA, aN, cr, bn, cl] = await Promise.all([
    loadLand(files, tr), loadInstances(files), png('world/control.png', 'rgba8unorm', 4), png('world/light.png', 'rgba8unorm', 4), png('world/sunvis.png', 'r8unorm', 1, true),
    optional(tiles('a.webp').then(i => bank.array(i, true, 'tiles')), () => arrayOf(g, [[118, 92, 58, 128], [70, 62, 44, 128], [146, 114, 80, 128], [176, 146, 108, 128], [196, 172, 136, 128], [150, 136, 116, 128], [150, 146, 138, 128]], true)),
    optional(tiles('n.jpg').then(i => bank.array(i, false, 'tile normals')), () => arrayOf(g, Array.from({ length: 7 }, () => [128, 128, 215, 255]), false)),
    optional(picture('tex/asphalt_a.webp').then(i => bank.plain(i, 'rgba8unorm-srgb', 'asphalt')), flat(98, 96, 92, 128)), optional(picture('tex/asphalt_n.jpg').then(i => bank.plain(i, 'rgba8unorm', 'asphalt normal')), flat(128, 128, 140)),
    optional(picture('tex/cracks.webp').then(i => bank.plain(i, 'rgba8unorm', 'cracks')), flat(0, 0, 0, 0)),
    optional(files.bytes('tex/bluenoise.png').then(decodePng).then(d => dataTexture(g, 'blue noise', d.w, d.h, 'rg8unorm', pair(d.data as Uint8Array, d.ch), 2)), () => dataTexture(g, 'white noise', 128, 128, 'rg8unorm', Uint8Array.from({ length: 128 * 128 * 2 }, () => Math.random() * 256), 2)),
    optional(picture('world/clouds.jpg', 2048).then(i => bank.plain(i, 'rgba8unorm', 'clouds')), flat(0, 0, 0, 0)),
    ...first,
  ] as const) as any as [Land, Awaited<ReturnType<typeof loadInstances>>, GPUTexture, GPUTexture, GPUTexture, GPUTexture, GPUTexture, GPUTexture, GPUTexture, GPUTexture, GPUTexture, GPUTexture];
  // without these there is no ride at all: they get another chance, and then the page says that the coast did not load
  const got = await Promise.all(first), away = new Set(FIRST.filter((f, i) => !got[i] && modelPath(files, f))), wait_ = (ms: number) => new Promise(ok => setTimeout(ok, ms));
  for (const f of ['rider_a', 'rider_anim', 'board', 'wagon', 'van', 'pickup']) for (let ms = 1000; away.has(f); ms *= 2) { if (ms > 4000) { clearInterval(tick); throw new Error(`${f} did not arrive`); } await wait_(ms); if (await optional(lib.add(f, how(f)), () => null)) away.delete(f); }
  const made = await skies, sky = (made && openSky(made, SUN, EVENING.haze)) ?? computeSky(SUN, { haze: EVENING.haze });
  clearInterval(tick); progress(0.93, 'Laying the road'); lib.flush(); const shapes: Shapes = { ...await bodies, nature: await nature ?? undefined }; const pages = await sunlit; baked = pages !== null;
  /** The rest of the land, placed when its models are there, and what of everything a rider can run into: that is always drawn, however few small things a tablet shows. */
  const late = (await more).filter(f => f !== null), placed: InstanceFile[] = [instances, ...late], solids = collectObstacles(placed, tr), firm = new Set(solids.map(o => o.id!));
  /** Made for other land it would leave holes in this one. */
  const table = await seen, fits = !!table && late.length === 2 && table.things === placed.reduce((n, f) => n + f.count, 0) && table.sum === sumOf(placed), sight = fits ? createSight(table, tr) : null; if (table && !fits) console.warn('world/sight.png belongs to other land: node tools/bake-sight.mjs');

  /* ---- shared state ---- */
  const frameLayout = layout(g, 'frame', ['uniform', 'samp', 'samp', 'tex'], 1 | 2 | 4), fu = new Float32Array(FRAME_FLOATS), fb = buffer(g, 'frame', FRAME_FLOATS * 4, U.uniform);
  const surface = createSurface(g, lite, frameLayout, baked), noise = lite ? noisePicture(g) : bn;
  let sAniso = dev.createSampler({ addressModeU: 'repeat', addressModeV: 'repeat', minFilter: 'linear', magFilter: 'linear', mipmapFilter: 'linear', maxAnisotropy: q.aniso });
  const sLinear = dev.createSampler({ minFilter: 'linear', magFilter: 'linear', mipmapFilter: 'linear' }), sShadow = dev.createSampler({ compare: 'less-equal', minFilter: 'linear', magFilter: 'linear' });
  let frameGroup = bind(g, frameLayout, [fb, sAniso, sLinear, noise], 'frame'), litGroup = frameGroup, groundGroup = frameGroup;
  const scene = createScene(g, lib, instances, frameLayout, SHADOW_FORMAT, surface, firm, sight);
  const rings = lite ? createRings(g, q.whole ? 768 : 512, { tilesA: tA, tilesN: tN, asphaltA: aA, asphaltN: aN, cracks: cr }, tr.data.bridge) : null, own = rings?.tiles ?? { tilesA: tA, tilesN: tN, asphaltA: aA, asphaltN: aN, cracks: cr };
  const terrain = createTerrain(g, land, { control, light, tilesA: own.tilesA, tilesN: own.tilesN }, scene.viewLayout, surface, q.terrain, q.relief, rings);
  const road = createRoad(g, tr, land, own, surface, scene.viewLayout, terrain.groundLayout, q.relief, rings, terrain.road);
  const skyLut = dataTexture(g, 'sky', SKY_W, SKY_H, 'rgba16float', halves(sky.lut), 8), pano = target(g, 'sky panorama', 1024, 512, 'rgba16float', T.sampled | T.target, 9);
  /** Shadow boxes around the camera, and one more layer that the lamps share. */
  const layers_ = () => (lite ? 2 : CASCADES + (q.lampShadows ? 1 : 0));
  let shadow = target(g, 'shadow', q.shadow, q.shadow, SHADOW_FORMAT, T.sampled | T.target, 1, layers_()), shadowViews: GPUTextureView[] = []; const cutShadow = () => { shadowViews = Array.from({ length: layers_() }, (_, i) => shadow.createView({ dimension: '2d', baseArrayLayer: i, arrayLayerCount: 1 })); }; cutShadow();
  const shade = pages ? createShade(g, files, pages) : null; if (shade) { // what is below somebody on the bridge is its deck, not the gorge
    const b = tr.data.bridge, s0 = (b.s0 + b.s1) / 2, mid = tr.at(s0), foot = createFooting((x, z) => { if (Math.hypot(x - mid.x, z - mid.z) < (b.s1 - b.s0) / 2 + 6) { const p = tr.project(x, z, s0), r = tr.at(p.s); if (r.flags & 4 && Math.abs(p.d) < r.hwr + 1.1) return tr.surfaceY(p.s, p.d); } return land.height(x, z); }); scene.footing = (x, y, z) => foot(x, y, z, toLight[1] / Math.hypot(toLight[0], toLight[2]));
  }
  /** Everything one binds again when a texture or sampler of it is replaced. */
  const regroup = () => {
    frameGroup = bind(g, frameLayout, [fb, sAniso, sLinear, noise], 'frame'); litGroup = groundGroup = frameGroup;
    if (lite) { const q2 = litGroups(g, surface, [fb, sAniso, sLinear, noise], [shadow.createView({ dimension: '2d-array' }), sShadow, skyLut, sunvis, ...(shade ? [shade.soil, shade.air] : [])], [light, pano]); litGroup = q2.lit; groundGroup = q2.ground; } scene.setFrame(frameGroup, litGroup);
  };
  const ALB = [0.30, 0.215, 0.125], panoPass = screenPass(g, 'panorama', PANORAMA, ['rgba16float'], ['tex', 'tex'], [frameLayout]); let night = false;
  /** If the sky under the moon has not come as a file it is worked out on the side (enrichOnce), or at once if somebody is quicker. */
  const sketch = skyInPieces(MOON, NIGHT); let moonlit = made && openSky(made, MOON, NIGHT.haze); const more1 = (enough: () => boolean): SkyData | null => { while (!moonlit) { const r = sketch.next(); if (r.done) moonlit = r.value; if (enough()) break; } return moonlit; };
  /** Where the light comes from, and what is right and up for somebody who looks from there. */
  let toLight: V3 = SUN, sr: V3 = [0, 0, 0], su: V3 = [0, 0, 0];
  /** Sun and sky, or moon and stars. Moonlight is sunlight once more, only blue to our eyes and faint: one matrix turns the day into the night. */
  function daylight(on: boolean): void {
    night = on; void shade?.light(on ? 'moon' : 'sun'); const L = (c: ArrayLike<number>, o = 0) => c[o] * 0.2126 + c[o + 1] * 0.7152 + c[o + 2] * 0.0722, dim = (c: ArrayLike<number>, k: number[], o = 0) => (on ? k.map(x => x * L(c, o)) : [c[o], c[o + 1], c[o + 2]]), PALE = [0.074, 0.100, 0.152], SKY = [0.029, 0.047, 0.092], now = on ? more1(() => false)! : sky; toLight = on ? MOON : SUN; sr = v3.norm(v3.cross([0, 1, 0], toLight)); su = v3.cross(toLight, sr);
    const sunE = dim(on ? now.sunE : v3.mul(now.sunE, EVENING.beam), PALE), zen = dim(now.zenithE, SKY), lut = now.lut.slice(); if (on) for (let i = 0; i < lut.length; i += 4) { const l = Math.min(L(lut, i), 1.1) ** 0.8, w = Math.min(1, l * 0.5); for (let k = 0; k < 3; k++) lut[i + k] = l * (SKY[k] * (1 - w) + PALE[k] * 0.62 * w) + [0.0011, 0.0019, 0.0042][k]; }
    // the shine around a low sun keeps its colour instead of burning out, and the sky gets the colours of dusk; rows and columns as in skyUv()
    else for (let y = 0, i = 0; y < SKY_H; y++) { const w = (y + 0.5) / SKY_H * 2 - 1, el = Math.sign(w) * w * w * 90; for (let x = 0; x < SKY_W; x++, i += 4) {
      const az = ((x + 0.5) / SKY_W) ** 2 * 180, tone = dusk(el, Math.hypot(az, el - EVENING.height)), l = L(lut, i), k = 1 / (1 + l * EVENING.roll); for (let j = 0; j < 3; j++) lut[i + j] = Math.max(0, (l + (lut[i + j] - l) * EVENING.rich) * k * tone[j]);
    } }
    g.queue.writeTexture({ texture: skyLut }, halves(lut), { bytesPerRow: SKY_W * 8 }, [SKY_W, SKY_H]);
    fu.set([...ALB.map((a, i) => a * (sunE[i] * 0.33 + zen[i]) / Math.PI), 0], F.ground); fu.set([...now.fogBeta, 0], F.fogBeta); for (let k = 0; k < 9; k++) fu.set(dim(now.sh, SKY, k * 3), F.sh + k * 4); if (on) for (let k = 0; k < 3; k++) fu[F.sh + k] += [0.0010, 0.0016, 0.0032][k];
    fu.set([...toLight, 0], F.sun); fu.set([...sunE, 0], F.sunE); fu.set([0.93, 0.37, 0.8, 0], F.wind); fu.set([on ? 1 : 0, 0, on ? 0.7 : 0.7 * EVENING.beam, 0], F.night); write(g, fb, 0, fu);
    const e = dev.createCommandEncoder(), r = e.beginRenderPass({ colorAttachments: [{ view: pano.createView({ baseMipLevel: 0, mipLevelCount: 1 }), loadOp: 'clear', storeOp: 'store' }] }); panoPass.draw(r, frameGroup, panoPass.bind([skyLut, cl])); r.end(); g.queue.submit([e.finish()]); generateMips(g, pano);
    if (!shade) rings?.forget();                                                           // hills and trees throw their shade another way
  }
  regroup(); daylight(false);

  /* ---- what comes later: characters and gear when somebody wears them, the rest of the land once the title is up ---- */
  const there = new Set(FIRST.filter(f => !away.has(f))), asked = new Set<string>(), pause = wait_;
  /** True once it is there. What did not arrive may be asked for again after a while; what this build does not have never comes. */
  const fetchModel = async (f: string): Promise<boolean> => {
    if (there.has(f)) return true; asked.add(f); let x = null; try { x = await lib.add(f, how(f)); } catch (e) { console.warn(`${f} stays away:`, String(e)); }
    if (x) { lib.flush(); there.add(f); return true; } if (modelPath(files, f)) setTimeout(() => asked.delete(f), 15000); return false;
  };
  const need = (f: string) => { if (there.has(f)) return true; if (!asked.has(f)) { asked.add(f); void fetchModel(f); } return false; };
  let enriching: Promise<void> | null = null; const enrich = () => (enriching ??= enrichOnce());
  /** Grass is a layer of its own and not one of the placed things: if its file only comes now, it is planted now. */
  const plant = () => { if (away.has('grass') && there.has('grass')) { away.delete('grass'); layers[1] = createGrass(shared); layers[1].resize?.(shared); } };
  async function enrichOnce(): Promise<void> {
    // the title begins in the dark, and there the pace is found: until then nothing may get in its way
    for (let i = 0; i < 15 && lite && q.name !== 'fixed' && !rhythm.known; i++) await pause(100);
    while (!more1(() => chores.over)) await chores.turn();
    const { whole } = quality, standing = () => joinInstances(whole ? placed : [instances]); let miss = [...away, ...(whole ? LATER.filter(f => modelPath(files, f)) : [])]; const fetch1 = async () => { const left: string[] = []; for (const f of miss) { if (!await fetchModel(f)) left.push(f); } const news = left.length < miss.length; miss = left; return news; };
    await fetch1(); plant(); if (whole) { if (late.length) await scene.fill(standing(), chores); enriched = true; }
    void shade?.fetch('moon');
    // everybody who can be met on the road, so that no race has to wait for a face
    if (whole) for (const f of ANYTIME) if (!there.has(f) && !asked.has(f)) await fetchModel(f);
    // what a bad connection kept away is tried again now and then
    for (let wait = 15000; miss.length && wait < 400000; wait *= 2) { await pause(wait); if (await fetch1()) { plant(); await scene.fill(standing(), chores); } }
  }
  let enriched = false;

  /* ---- passes ---- */
  const aoFormat = (q: Quality): GPUTextureFormat => (q.bounce ? 'rgba16float' : 'rg16float');
  const hdr = g.hdr, args = (...x: Parameters<typeof screenPass> extends [any, ...infer A] ? A : never) => x, make = (q: Quality) => ({ light: args('light', LIGHT, [hdr], ['tex', 'tex', 'tex', 'depth', 'depth-array', 'samp-cmp', 'tex', 'tex', 'tex', 'tex', 'tex', 'tex', 'tex', 'tex-uf', 'tex', 'tex'], [frameLayout], { constants: { SOFT: q.soft ? 1 : 0, CONTACT: q.contact ? 1 : 0, BOUNCE: q.bounce, MIRROR: q.mirror, LAMP_SHADOWS: Math.min(MAX_SPOTS, q.lampShadows) } }),
    ao: args('ao', AO, [aoFormat(q)], ['depth', 'tex', 'tex', 'tex'], [frameLayout], { constants: { SLICES: q.aoSlices, STEPS: q.aoSteps, BOUNCE: q.bounce } }),
    aoBlur: q.bounce ? args('ao blur', BOUNCE_BLUR, ['rgba16float'], ['tex', 'depth'], [frameLayout]) : args('ao blur', AO_BLUR, ['rg16float'], ['tex']),
    vol: args('volume', VOLUME, ['rgba16float'], ['depth', 'depth-array', 'samp-cmp', 'tex', 'tex', 'tex-uf'], [frameLayout], { constants: { STEPS: q.volumeSteps } }) }); const build = () => { const m = make(q); return { light: screenPass(g, ...m.light), ao: screenPass(g, ...m.ao), aoBlur: screenPass(g, ...m.aoBlur), vol: screenPass(g, ...m.vol) }; }; let varied = lite ? null as any as ReturnType<typeof build> : build(), wanted: Quality | null = null;
  const fixed = () => {
    const taa = screenPass(g, 'temporal', TEMPORAL, ['rgba16float'], ['tex', 'tex', 'tex', 'depth', 'tex'], [frameLayout]);
    const tile1 = screenPass(g, 'tile max', TILE_MAX, ['rg16float'], ['tex']), tile2 = screenPass(g, 'tile near', TILE_NEAR, ['rg16float'], ['tex']), blurPass = screenPass(g, 'motion blur', BLUR, [hdr], ['tex', 'tex', 'depth', 'tex', 'uniform'], [frameLayout]);
    const down0 = screenPass(g, 'bloom first', DOWN, [hdr], ['tex', 'samp'], [], { constants: { FIRST: 1 } }), down = screenPass(g, 'bloom down', DOWN, [hdr], ['tex', 'samp']);
    const add: GPUBlendState = { color: { srcFactor: 'one', dstFactor: 'one' }, alpha: { srcFactor: 'one', dstFactor: 'one' } }, up = screenPass(g, 'bloom up', UP, [{ format: hdr, blend: add }], ['tex', 'samp'], [], { constants: { GAIN: 0.85 } });
    const finalSlots = ['tex', 'tex', 'depth', 'uniform'] as const, finalPass = screenPass(g, 'final', FINAL, [g.format], [...finalSlots], [frameLayout], { vertexEntry: 'vsFinal' }), stillPass = screenPass(g, 'still', FINAL, ['rgba8unorm'], [...finalSlots], [frameLayout], { vertexEntry: 'vsFinal' });
    return { taa, tile1, tile2, blurPass, down0, down, up, finalPass, stillPass };
  }, { taa, tile1, tile2, blurPass, down0, down, up, finalPass, stillPass } = lite ? {} as ReturnType<typeof fixed> : fixed();
  const blurU = buffer(g, 'blur options', 16, U.uniform), finalU = buffer(g, 'final options', 80, U.uniform);
  const layers: Layer[] = [];
  const shared: Shared = { g, surface, files, frameLayout, viewLayout: scene.viewLayout, terrain, land, lib, scene, sky, quality: q, track: tr, shade, maps: gl ? { control: kept.get('world/control.png')!, light: kept.get('world/light.png')! } : null, tex: { skyLut, clouds: cl, pano, sunvis, light, control, shadow, shadowSampler: sShadow, tilesA: tA, tilesN: tN }, targets: { depth: null as any, vol: null as any, hdrFormat: hdr, behind: null as any, hist: [] }, need, sight };
  if (rings) { shared.tex.tilesA = own.tilesA; shared.tex.tilesN = own.tilesN; await rings.ready(); }
  progress(0.96, 'Filling the sea'); const effects = createEffects(shared, lite ? 220 : 700), glows = createGlows(shared); layers.push(createOcean(shared), createGrass(shared), createWires(shared), createGlass(shared), createAir(shared), effects, glows); await shadersReady(); await gl?.settled(/^(ring |marks|vs_puff|vs_mote|glows|ocean|grass|wires|glass|to a file)/);

  /* ---- targets ---- */
  const ctx = offscreen ? null : gl?.context ?? canvas.getContext('webgpu')!; ctx?.configure({ device: dev, format: g.format, alphaMode: 'opaque' }); let screenTex: GPUTexture | null = null;
  interface Targets { g: GPUTexture[]; depth: GPUTexture; behind: GPUTexture; ao: GPUTexture[]; vol: GPUTexture; hdr: GPUTexture; /** The picture before particles and lights in the air were drawn over it. */ plain: GPUTexture; hist: GPUTexture[]; tiles: GPUTexture[]; post: GPUTexture; bloom: GPUTexture[]; groups: Record<string, GPUBindGroup[]> }
  /** Step of the light way (see STEPS). */
  let step1 = clamp(typeof start === 'number' ? start : start.step, 0, q.whole ? STEPS.length - 1 : 1); if (lite) q = { ...q, ...STEPS[step1] };
  /** Finds the pace of the light way. `began`: when the page took up the picture that is being drawn, 0: nobody asked whether it is due, so nothing is learnt from it. */
  const rhythm = createRhythm(typeof start === 'number' ? step1 : { ...start, step: step1 }); let began = 0, aside = 0;
  let W = 0, H = 0, w = 0, h = 0, t: Targets | null = null, scale = q.scale, flip = 0, frame = 0, valid = false, ready = false;

  /** `keep`: only the inner resolution changes, so what belongs to the screen stays, history and exposure included. */
  const light1: Lite | null = lite ? createLite(g, frameLayout, { skyLut: () => skyLut, clouds: cl }, finalU) : null, nothing = lite ? dataTexture(g, 'no shafts', 1, 1, 'rgba8unorm', new Uint8Array([0, 0, 0, 255]), 4) : null;
  /** The light way: how many pixels are drawn, and pictures that have room for the most there can be at this step. They are made anew only when the canvas gets another size, or the step does and nobody sees it. */
  function room(unseen: boolean) {
    const fixed = q.name === 'fixed', snap = (k: number) => (k > 0.97 ? 1 : k), top = snap(fixed ? scale : Math.min(1, Math.sqrt(q.maxPixels / (W * H)))); scale = fixed ? top : Math.min(top, snap(Math.sqrt((pinned ? pinned.scale ** 2 * most(pinned.step) : rhythm.pixels * 1e6) / (W * H)))); w = Math.max(16, Math.round(W * scale)); h = Math.max(16, Math.round(H * scale));
    const rw = Math.max(16, Math.round(W * top)), rh = Math.max(16, Math.round(H * top)), l = light1!; if (unseen || l.width < w || l.height < h) l.allocate(rw, rh); l.part(w, h);
  }
  function allocate(keep = false) {
    if (light1) { room(true); shared.targets.vol = nothing!; if (!keep) valid = false; for (const l of layers) l.resize?.(shared); return; }
    if (t) { for (const x of [...t.g, t.depth, t.behind, ...t.ao, t.vol, t.hdr, t.plain, ...t.tiles, ...(keep ? [] : [...t.hist, t.post, ...t.bloom])]) x.destroy(); }
    const old = keep ? t : null;
    w = Math.max(16, Math.round(W * scale)); h = Math.max(16, Math.round(H * scale)); const S = T.sampled | T.target;
    const gb = G_FORMATS.map((f, i) => target(g, `g${i}`, w, h, f, S)), depth = target(g, 'depth', w, h, DEPTH, S | T.copySrc), behind = target(g, 'depth behind', q.mirror ? w : 1, q.mirror ? h : 1, DEPTH, S | T.copyDst), ao = [0, 1].map(i => target(g, `ao${i}`, w >> 1, h >> 1, aoFormat(q), S)), vol = target(g, 'volume', w / q.volumeDiv | 0, h / q.volumeDiv | 0, 'rgba16float', S);
    const lit = target(g, 'hdr', w, h, hdr, S | T.copySrc), plain = target(g, 'plain', w, h, hdr, T.sampled | T.copyDst), hist = old?.hist ?? [0, 1].map(i => target(g, `history${i}`, W, H, 'rgba16float', S)), tl = [0, 1].map(i => target(g, `tiles${i}`, Math.ceil(w / 16), Math.ceil(h / 16), 'rg16float', S)), post = old?.post ?? target(g, 'post', W, H, hdr, S);
    const bloom: GPUTexture[] = old?.bloom ?? []; if (!old) for (let i = 1; i <= 6; i++) bloom.push(target(g, `bloom${i}`, Math.max(1, W >> i), Math.max(1, H >> i), hdr, S | T.copySrc));
    t = {
      g: gb, depth, behind, ao, vol, hdr: lit, plain, hist, tiles: tl, post, bloom, groups: {
        ao: hist.map(x => varied.ao.bind([depth, gb[1], gb[3], x])), aoBlur: [varied.aoBlur.bind(q.bounce ? [ao[0], depth] : [ao[0]])], vol: [varied.vol.bind([depth, shadow, sShadow, skyLut, sunvis, terrain.heightTex])],
        light: hist.map(x => varied.light.bind([gb[0], gb[1], gb[2], depth, shadow, sShadow, skyLut, cl, pano, ao[1], vol, sunvis, light, terrain.heightTex, gb[3], x])),
        taa: [0, 1].map(i => taa.bind([lit, hist[1 - i], gb[3], depth, plain])), tile1: [tile1.bind([gb[3]])], tile2: [tile2.bind([tl[0]])], blur: [0, 1].map(i => blurPass.bind([hist[i], gb[3], depth, tl[1], blurU])),
        down: bloom.map((_, i) => (i ? down : down0).bind([i ? bloom[i - 1] : post, sLinear])), up: bloom.slice(1).map(b => up.bind([b, sLinear])), final: [finalPass.bind([post, bloom[0], depth, finalU])], still: [stillPass.bind([post, bloom[0], depth, finalU])],
      },
    };
    shared.targets.depth = depth; shared.targets.vol = vol; shared.targets.behind = behind; shared.targets.hist = hist; if (!keep) valid = false; for (const l of layers) l.resize?.(shared);
  }

  /* ---- camera and shadow boxes ---- */
  // how large the canvas is on the page: told when it changes and not asked for every name in every picture, for a page with something new on it is laid out before it answers
  const onPage = { w: canvas.clientWidth, h: canvas.clientHeight }; if (globalThis.ResizeObserver) new ResizeObserver(([e]) => { onPage.w = e.contentRect.width; onPage.h = e.contentRect.height; }).observe(canvas);
  const proj = m4.make(), view = m4.make(), clean = m4.make(), vp = m4.make(), inv = m4.make(), prevVP = m4.make(), jp = m4.make(), planes = new Float32Array(24), boxes = Array.from({ length: CASCADES }, () => m4.make()), prevEye: V3 = [0, 0, 0]; let pj = [0, 0], prevTime = 0;
  function fitBox(c: number, eye: V3, fwd: V3, tx: number, ty: number) {
    const near = c ? q.splits[c - 1] * 0.86 : 0.05, far = q.splits[c] * 1.04, k = tx * tx + ty * ty, cd = Math.min(far, (near + far) * 0.5 * (1 + k)), r = Math.ceil(Math.sqrt((far - cd) ** 2 + far * far * k) * 1.02 * 8) / 8, texel = 2 * r / q.shadow;
    const at = v3.mad(eye, fwd, cd), sx = Math.round(v3.dot(at, sr) / texel) * texel, sy = Math.round(v3.dot(at, su) / texel) * texel, sz = v3.dot(at, toLight), o = v3.add(v3.add(v3.mul(sr, sx), v3.mul(su, sy)), v3.mul(toLight, sz + BOX / 2)), b = boxes[c];
    // rows: right, up, towards the ground
    b.set([sr[0] / r, su[0] / r, -toLight[0] / BOX, 0, sr[1] / r, su[1] / r, -toLight[1] / BOX, 0, sr[2] / r, su[2] / r, -toLight[2] / BOX, 0, -v3.dot(sr, o) / r, -v3.dot(su, o) / r, v3.dot(toLight, o) / BOX, 1]);
    fu.set(b, F.shadow + c * 16); fu[F.texel + c] = texel;
  }
  const halton = (i: number, b: number) => { let f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; };

  /** Lamps of this frame and those of them that throw shadows. */
  const spots = lite ? null : createSpots(), burning = new Float32Array(MAX_LAMPS * 12), ONE = [1, 0, 0, 0]; let burnt = 0;
  let exposure = 1, target0 = 1, since = 0; const meterBuf = [0, 1, 2].map(i => ({ b: dev.createBuffer({ label: `meter${i}`, size: METER, usage: U.copyDst | U.mapRead }), busy: false }));
  /** How to copy the last bloom level, all of it whatever the shape of the screen. */
  const meterCopy = (x: GPUTexture) => { const row = Math.ceil(x.width * (hdr === 'rgba16float' ? 8 : 4) / 256) * 256; return { row, h: Math.min(64, x.height, Math.floor(METER / row)) }; };
  const ts = g.timestamps ? { set: dev.createQuerySet({ type: 'timestamp', count: 2 }), res: buffer(g, 'ts', 16, U.query | U.copySrc), read: dev.createBuffer({ size: 16, usage: U.copyDst | U.mapRead }), busy: false } : null; let gpuMs = 0, cpuMs = 0, lastAt = 0, timing = false, card = 0, sharp = 0.5, smooth = 60, mode: Mode = 'auto';
  const pacer = createPacer(q.minScale, q.scale);
  /** The speed test has said how to draw, see `fix`. */
  let pinned: { step: number; scale: number } | null = null; const most = (step: number) => Math.min(W * H, STEPS[step].maxPixels);

  let clocked = false;
  function encode(enc: GPUCommandEncoder, out: GPUTextureView, f: FrameInput, still: boolean) {
    if (engine.without) enc = without(enc, engine.without, !!gl);
    const c: FrameContext = { time: f.time, dt: f.dt, eye: [f.camera.x, f.camera.y, f.camera.z], planes, viewProj: clean, speed: f.speed, frame, frameGroup, litGroup, quality: q, night, last: flip, boxes, active: [] };
    const fresh = f.cut || !valid, active = c.active = lite ? [true, frame % 2 === 0 || fresh, false, false] : [true, true, frame % 2 === 0 || fresh, frame % 4 === 1 || fresh], fwd = v3.norm(v3.sub([f.camera.tx, f.camera.ty, f.camera.tz], c.eye));
    // with baked shadows the two boxes hold nothing but what moves, little enough to draw both for every picture, and grass throws none
    if (shade) { shade.update(fu, c.eye, fwd, f.dt, fresh); const holds = fitBoxes(scene.casters(), c.eye, fwd, toLight, boxes, fu, q.shadow, BOX); active[0] = holds[0]; active[1] = holds[1]; c.active = [false, false, false, false]; for (let i = 0; i < 2; i++) if (active[i]) scene.setView(i + 1, boxes[i]); }
    else for (let i = 0; i < CASCADES; i++) if (active[i]) { fitBox(i, c.eye, fwd, fu[F.lens], fu[F.lens + 1]); scene.setView(i + 1, boxes[i]); }
    if (spots) { spots.place(fu, burning, burnt, q.lampShadows, c.eye, fwd, f.hero, f.dt, fresh); scene.spots(night ? Math.min(MAX_SPOTS, q.lampShadows) : 0); for (let i = 0; i < MAX_SPOTS; i++) if (spots.on[i]) scene.setView(CASCADES + 1 + i, spots.views[i], ONE); }
    scene.setView(0, vp); write(g, fb, 0, fu);
    sight?.look(c.eye);
    terrain.select(c.eye, planes, sight, H / 2 / fu[F.lens + 1]); scene.prepare(enc, planes, boxes, active, c.eye, q.lod * 0.577 / fu[F.lens + 1], q.density, fwd); for (const l of layers) l.compute?.(enc, c);
    const first = clocked ? active.indexOf(true) : -1; if (first < 0) clocked = false;                   // where the card's clock starts; in a picture without a shadow it does not run
    for (let i = 0; i < CASCADES; i++) if (active[i]) {
      const p = enc.beginRenderPass({ label: `shadow ${i}`, colorAttachments: [], depthStencilAttachment: { view: shadowViews[i], depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' }, ...(i === first ? { timestampWrites: { querySet: ts!.set, beginningOfPassWriteIndex: 0 } } : {}) });
      p.setBindGroup(0, frameGroup); p.setBindGroup(1, scene.viewGroup(i + 1)); scene.drawShadow(p, i); p.setBindGroup(0, frameGroup); p.setBindGroup(1, scene.viewGroup(i + 1)); if (!shade) for (const l of layers) l.shadow?.(p, i, c); p.end();
    }
    if (spots?.on.includes(true)) {
      const p = enc.beginRenderPass({ label: 'lamp shadows', colorAttachments: [], depthStencilAttachment: { view: shadowViews[CASCADES], depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } }), parts = q.lampShadows > 1 ? 2 : 1, size = Math.floor(q.shadow / parts);
      for (let i = 0; i < MAX_SPOTS; i++) if (spots.on[i]) {
        p.setViewport((i & 1) * size, (i >> 1) * size, size, size, 0, 1); const groups = () => { p.setBindGroup(0, frameGroup); p.setBindGroup(1, scene.viewGroup(CASCADES + 1 + i)); }; groups(); scene.drawSpot(p, i, spots.planes[i]);
        if (fu[F.spot + i * 4 + 1] < 1) { groups(); for (const l of layers) l.shadow?.(p, 0, c); }      // grass in the beams, not under the street lamps
      } p.end();
    }
    rings?.paint(enc, c.eye, fwd, f.dt, (p, ...at) => { p.setBindGroup(0, groundGroup); terrain.paint(p); road.paint(p, ...at); });
    if (light1) {
      const both = (p: GPURenderPassEncoder, group: GPUBindGroup) => { p.setBindGroup(0, group); p.setBindGroup(1, scene.viewGroup(0)); };
      write(g, finalU, 0, new Float32Array([f.fade ** (1 / 2.4), 0.028, f.cut ? 0 : f.motionBlur * f.speed * q.rush, 0.30]));
      light1.encode(enc, frameGroup, night, {
        solid(p) { both(p, litGroup); scene.draw(p); both(p, groundGroup); p.setBindGroup(2, terrain.ground); road.draw(p, planes, sight, c.eye, H / 2 / fu[F.lens + 1]); terrain.draw(p); road.drawMarks(p); both(p, litGroup); for (const l of layers) l.opaque?.(p, c); },
        over(p) { for (const l of layers) { both(p, litGroup); l.forward?.(p, c); } for (const l of layers) l.over?.(p, c); },
      }); light1.show(enc, out, frameGroup, still, clocked ? { querySet: ts!.set, endOfPassWriteIndex: 1 } : undefined); return;
    }
    const G = t!.groups;
    { const p = enc.beginRenderPass({ label: 'surfaces', colorAttachments: t!.g.map(x => ({ view: x.createView(), loadOp: 'clear' as const, storeOp: 'store' as const, clearValue: [0, 0, 0, 0] })), depthStencilAttachment: { view: t!.depth.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'store' } });
      const groups = () => { p.setBindGroup(0, frameGroup); p.setBindGroup(1, scene.viewGroup(0)); };
      groups(); scene.draw(p); groups(); p.setBindGroup(2, terrain.ground); road.draw(p, planes, sight); terrain.draw(p); for (const l of layers) l.opaque?.(p, c); groups(); road.drawMarks(p); p.end(); }
    const screen = (label: string, view: GPUTexture | GPUTextureView, pass: ScreenPass, ...b: GPUBindGroup[]) => { const p = enc.beginRenderPass({ label, colorAttachments: [{ view: view instanceof GPUTexture ? view.createView() : view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }], ...(label === 'final' && clocked ? { timestampWrites: { querySet: ts!.set, endOfPassWriteIndex: 1 } } : {}) }); pass.draw(p, ...b); p.end(); };
    screen('ao', t!.ao[0], varied.ao, frameGroup, G.ao[flip]); screen('ao blur', t!.ao[1], varied.aoBlur, ...(q.bounce ? [frameGroup] : []), G.aoBlur[0]); screen('volume', t!.vol, varied.vol, frameGroup, G.vol[0]); screen('light', t!.hdr, varied.light, frameGroup, G.light[flip]);
    if (q.mirror) enc.copyTextureToTexture({ texture: t!.depth }, { texture: t!.behind }, [w, h]);
    if (layers.some(l => l.forward)) {
      const p = enc.beginRenderPass({ label: 'forward', colorAttachments: [{ view: t!.hdr.createView(), loadOp: 'load', storeOp: 'store' }, { view: t!.g[3].createView(), loadOp: 'load', storeOp: 'store' }], depthStencilAttachment: { view: t!.depth.createView(), depthLoadOp: 'load', depthStoreOp: 'store' } });
      for (const l of layers) { p.setBindGroup(0, frameGroup); p.setBindGroup(1, scene.viewGroup(0)); l.forward?.(p, c); } p.end();
    }
    enc.copyTextureToTexture({ texture: t!.hdr }, { texture: t!.plain }, [w, h]);
    { const p = enc.beginRenderPass({ label: 'over', colorAttachments: [{ view: t!.hdr.createView(), loadOp: 'load', storeOp: 'store' }] }); for (const l of layers) l.over?.(p, c); p.end(); }
    flip ^= 1; screen('temporal', t!.hist[flip], taa, frameGroup, G.taa[flip]); screen('tiles', t!.tiles[0], tile1, G.tile1[0]); screen('tiles near', t!.tiles[1], tile2, G.tile2[0]);
    write(g, blurU, 0, new Float32Array([f.cut || !valid ? 0 : clamp(f.motionBlur / 45 / Math.max(f.dt, 1 / 240), 0, 3), f.camera.focus, f.camera.aperture, q.blurSamples])); screen('motion blur', t!.post, blurPass, frameGroup, G.blur[flip]);
    t!.bloom.forEach((b, i) => screen('bloom down', b, i ? down : down0, G.down[i])); for (let i = t!.bloom.length - 2; i >= 0; i--) { const p = enc.beginRenderPass({ label: 'bloom up', colorAttachments: [{ view: t!.bloom[i].createView(), loadOp: 'load', storeOp: 'store' }] }); up.draw(p, G.up[i]); p.end(); }
    write(g, finalU, 0, new Float32Array([f.fade, 0.028, sharp, 0.30])); screen('final', out, still ? stillPass : finalPass, frameGroup, still ? G.still[0] : G.final[0]);
  }

  function setFrame(f: FrameInput) {
    const cam = f.camera, eye: V3 = [cam.x, cam.y, cam.z], ty = Math.tan(cam.fov / 2), tx = ty * W / H; m4.perspective(proj, cam.fov, W / H, NEAR_PLANE); m4.look(view, eye, [cam.tx, cam.ty, cam.tz], cam.roll); m4.mul(clean, proj, view);
    const k = 1 + frame % jitterSteps(scale), jx = lite ? 0 : (halton(k, 2) - 0.5) / w, jy = lite ? 0 : (halton(k, 3) - 0.5) / h; jp.set(proj); jp[8] -= jx * 2; jp[9] += jy * 2; m4.mul(vp, jp, view); m4.invert(inv, vp);
    if (f.cut || !valid) { prevVP.set(clean); prevEye[0] = eye[0]; prevEye[1] = eye[1]; prevEye[2] = eye[2]; prevTime = f.time; pj = [jx, jy]; }
    fu.set(vp, F.viewProj); fu.set(inv, F.invViewProj); fu.set(clean, F.cleanViewProj); fu.set(prevVP, F.prevViewProj); fu.set(view, F.view); fu.set([...eye, NEAR_PLANE], F.cam); fu.set([...prevEye, f.dt], F.prevCam); fu[F.sun + 3] = f.time; fu[F.sunE + 3] = prevTime;
    fu.set([w, h, 1 / w, 1 / h, W, H, 1 / W, 1 / H, jx, jy, pj[0], pj[1], ...q.splits], F.res); fu.set([tx, ty, frame, exposure * (f.exposure ?? 1)], F.lens); fu.set([0.0011, 0.045, 150, 0.78], F.haze); fu[F.wind + 3] = lite ? 0 : clamp(Math.log2(w / W), -1, 0) - FINER; fu[F.misc] = BOX; fu[F.misc + 1] = 1; fu[F.misc + 2] = f.speed; since = frame === 0 || f.cut || !valid ? 0 : since + 1; fu.set([...f.hero, 1 / (since + 1)], F.hero); fu[F.night + 3] = q.mirror;
    if (lite || frame === 0 || f.cut || !valid) fu[F.lens + 2] = 0;
    frustumPlanes(clean, planes);
  }

  /** The size of the canvas in the light way, as a share of what was asked for. It follows the number of drawn pixels, but only when nobody sees it change: in the dark after a cut, and once more when a look has ended there. */
  /** `beyond`: millions of pixels that did not fit into a window that has become smaller; they come back with it. */
  let wide = 0, wished = '', unseen = false, room1 = 0, beyond = 0; const canvasFor = (nw: number, nh: number): number => {
    const all = Math.max(1, nw * nh), now = `${nw} ${nh} ${q.name === 'fixed'}`, best = Math.min(1, CANVAS.rows * (quality.whole ? 1 : 2 / 3) / Math.min(nw, nh), Math.sqrt(CANVAS.most / all)); if (q.name === 'fixed' || pinned) { wished = pinned ? '' : now; return best; }
    const back = beyond > 0 && now !== wished && rhythm.found.pixels > room1 * 0.9, had = back ? beyond : rhythm.found.pixels; let want = Math.sqrt(CANVAS.per * had * 1e6 / all); if (want > best * 0.88) want = best; if (now === wished && !(unseen && Math.abs(Math.log(want / wide)) > 0.09)) return wide;
    wished = now; wide = want; const most = all * best * best / 1e6, here = all * wide * wide / 1e6; beyond = had > here ? had : 0; room1 = here; rhythm.limits(STEPS.slice(0, quality.whole ? 4 : 2).map(x => Math.min(x.maxPixels / 1e6, here)), LEAST(most), GOOD(most), back ? had : undefined); return wide;
  };
  /** Before a picture of the light way: does what the pace has decided. False if there is nothing new to see: while a ride is paused every eighth picture is enough, and the phone cools down. */
  let riding = false; const FREE = 12;
  let held = 0, stands = -1, looking = false; function follow(f: FrameInput): boolean {
    if (q.name === 'fixed') return true; if (pinned) { if (pinned.step !== step1 || q.grass !== STEPS[pinned.step].grass) { step1 = pinned.step; q = { ...q, ...STEPS[step1] }; shared.quality = q; } room(false); return true; } const black = f.cut && f.fade < 0.1; if (f.cut) { if (began) rhythm.cut(black); stands = -1; } unseen = black || (looking && !rhythm.looking); looking = rhythm.looking;
    if (began && f.time === stands && f.fade >= 1 && ++held % 8) { began = 0; return false; } stands = f.time;
    // the grass stands in a lattice that belongs to the step: another one is a meadow planted anew, so it waits for a cut. While a richer land is only being tried it stays, too
    const { step } = rhythm, grass = f.cut ? STEPS[rhythm.found.step].grass : q.grass; if (step !== step1 || grass !== q.grass) { step1 = step; q = { ...q, ...STEPS[step], grass }; shared.quality = q; } room(black); return true;
  }
  const engine: Engine = {
    rings,
    shared, road, effects, glows, layers, g, loaded: quality, get step() { return step1; }, get quality() { return q; }, get struggling() { return !wanted && (lite ? rhythm.slow && step1 === 0 : pacer.slow); },
    get faster() { return lite && q.name !== 'fixed' ? rhythm.faster : 0; },
    get found() { return lite && rhythm.known ? rhythm.found : null; }, due(t) { if (!lite || q.name === 'fixed' || pinned) return true; const yes = rhythm.due(t); if (yes) began = performance.now(); return yes; },
    setQuality(n) {
      if (n.lite !== lite || (wanted?.name === n.name && n.name !== 'fixed')) return;                                 // the way of drawing is chosen once, when the page loads
      // everything that belongs to a quality changes in one go, once the shaders for it are ready
      const change = () => {
        const s = n.shadow !== q.shadow || !n.lampShadows !== !q.lampShadows; q = lite ? { ...n, ...STEPS[step1] } : n; shared.quality = n; pacer.range(n.minScale, n.scale); scale = lite || n.name === 'fixed' ? n.scale : pacer.scale; wanted = null;
        terrain.relief(q.relief); road.relief(q.relief);
        if (s) { shadow.destroy(); shadow = target(g, 'shadow', q.shadow, q.shadow, SHADOW_FORMAT, T.sampled | T.target, 1, layers_()); shared.tex.shadow = shadow; cutShadow(); }
        sAniso = dev.createSampler({ addressModeU: 'repeat', addressModeV: 'repeat', minFilter: 'linear', magFilter: 'linear', mipmapFilter: 'linear', maxAnisotropy: q.aniso }); regroup(); if (W) allocate();
      };
      if (lite || !(['soft', 'contact', 'aoSlices', 'aoSteps', 'volumeSteps', 'bounce', 'mirror', 'lampShadows'] as const).some(k => n[k] !== q[k])) return change();
      wanted = n; const m = make(n); Promise.all([screenPassLater(g, ...m.light), screenPassLater(g, ...m.ao), screenPassLater(g, ...m.vol), screenPassLater(g, ...m.aoBlur)]).then(([light, ao, vol, aoBlur]) => { if (wanted !== n) return; varied = { light, ao, aoBlur, vol }; change(); }, e => { console.warn('quality stays as it is:', String(e)); if (wanted === n) wanted = null; });
    },
    without: null, get scale() { return lite && q.name !== 'fixed' ? Math.sqrt(w * h / most(step1)) : scale; }, get drawn() { return [w, h] as const; }, begin(at) { pinned = null; wished = ''; beyond = 0; rhythm.limits(STEPS.map(x => x.maxPixels / 1e6).slice(0, quality.whole ? 4 : 2), 0.1, 0.55); rhythm.take(at); },
    fix(at) {
      if (lite) { began = 0; stands = -1; wished = ''; pinned = at && { step: clamp(Math.round(at.step), 0, quality.whole ? STEPS.length - 1 : 1), scale: clamp(at.scale, 0.3, 1) }; return; }
      pinned = at; scale = at ? clamp(at.scale, 0.3, 1) : pacer.scale; if (W) allocate(true);
    },
    tune(o) {
      if (o.sharpness !== undefined) sharp = clamp(o.sharpness, 0, 1); if (o.smooth) smooth = o.smooth; if (o.screen) pacer.screen(o.screen); pacer.tune(mode = o.upscaling ?? mode, smooth); if (o.screen) rhythm.screen(o.screen); rhythm.aim(smooth);
      if (lite || (q.name === 'fixed' && mode === 'auto')) return; if (Math.abs(pacer.scale - scale) > 1e-3) { scale = pacer.scale; if (W) allocate(true); }
    },
    resize(nw, nh) {
      if (!(nw > 16 && nh > 16)) return;                                                              // a page that nobody sees yet has no size, and says nothing about how much there is to draw
      const k = lite ? canvasFor(nw, nh) : Math.min(1, Math.sqrt(q.maxPixels / Math.max(1, nw * nh))); nw = Math.max(16, Math.round(nw * k)); nh = Math.max(16, Math.round(nh * k)); if (nw === W && nh === H && ready) return; ready = true; stands = -1; W = nw; H = nh; if (ctx) { canvas.width = W; canvas.height = H; } else { screenTex?.destroy(); screenTex = target(g, 'screen', W, H, g.format, T.target); } allocate();
    },
    render(f) {
      if (!ready) return; if (lite && !follow(f)) { aside = chores.picture(FREE); return; } const t0 = performance.now(); setFrame(f); const enc = dev.createCommandEncoder({ label: 'frame' }), view = (ctx ? ctx.getCurrentTexture() : screenTex!).createView(); clocked = !!ts && !ts.busy; encode(enc, view, f, false); const timed = clocked;
      if (timed) { enc.resolveQuerySet(ts!.set, 0, 2, ts!.res, 0); enc.copyBufferToBuffer(ts!.res, 0, ts!.read, 0, 16); }
      const m = frame % 6 === 0 ? meterBuf.find(b => !b.busy) : undefined, last = light1?.meter ?? t!.bloom[5], mc = meterCopy(last); if (m) enc.copyTextureToBuffer({ texture: last }, { buffer: m.b, bytesPerRow: mc.row }, [last.width, mc.h]);
      g.queue.submit([enc.finish()]);
      if (m) { m.busy = true; const lw = last.width, lh = last.height; m.b.mapAsync(1).then(() => { target0 = meter(new Uint32Array(m.b.getMappedRange()), lw, mc.h, lh, mc.row / 4, hdr, night); m.b.unmap(); m.busy = false; }, () => { m.busy = false; }); }
      if (timed) { ts!.busy = true; ts!.read.mapAsync(1).then(() => { const a = new BigUint64Array(ts!.read.getMappedRange()), ms = Number(a[1] - a[0]) / 1e6; if (ms > 0 && ms < 1000) card = ms; if (ms > 0 && ms < 1000) gpuMs = gpuMs ? gpuMs * 0.9 + ms * 0.1 : ms; ts!.read.unmap(); ts!.busy = false; }, () => { ts!.busy = false; }); }
      exposure += (target0 - exposure) * (f.cut || !valid ? 1 : 1 - Math.exp(-f.dt * 1.6)); prevVP.set(clean); prevEye[0] = f.camera.x; prevEye[1] = f.camera.y; prevEye[2] = f.camera.z; prevTime = f.time; pj = [fu[F.jitter], fu[F.jitter + 1]]; frame++; valid = true; cpuMs = cpuMs * 0.95 + (performance.now() - t0) * 0.05;
      if (pinned) return;
      // keep the frame time in range by trading resolution; without GPU timers the time until the work is reported done stands in for it
      const step = t0 - lastAt; lastAt = t0;
      if (!ts && !timing && frame % (lite && rhythm.known && !rhythm.looking ? 12 : 4) === 0) { timing = true; const from = performance.now(); void g.queue.onSubmittedWorkDone().then(() => { card = performance.now() - from; timing = false; }, () => { timing = false; }); }
      const got = card, from = began || t0, turn = lite ? rhythm.every * rhythm.refresh : pacer.budget, stumbled = step > turn * 1.4 && step < 1000; card = 0;
      if (q.name === 'fixed') { chores.picture(FREE); return; } if (lite) { if (began) rhythm.drew(performance.now() - began + aside, got, !!ts); began = 0; } else if (pacer.frame(step, got, !!ts)) { scale = pacer.scale; allocate(true); }
      // what is still arriving gets what is left of this picture's time, and while somebody rides two milliseconds at most, a quarter of that after a stumble; nothing for the third of a second in which the pace is found
      const left = turn * 0.8 - (performance.now() - from); aside = chores.picture(lite && rhythm.looking ? 0 : riding ? clamp(left, 0.5, 2) * (stumbled ? 0.25 : 1) : clamp(left, 3, turn * 0.6));
    },
    async settle() {
      rings?.rush();
      const last = light1?.meter ?? t!.bloom[5], mc = meterCopy(last), lw = last.width, lh = last.height, b = dev.createBuffer({ size: METER, usage: U.copyDst | U.mapRead }), e = dev.createCommandEncoder();
      e.copyTextureToBuffer({ texture: last }, { buffer: b, bytesPerRow: mc.row }, [lw, mc.h]); g.queue.submit([e.finish()]); await b.mapAsync(1); exposure = target0 = meter(new Uint32Array(b.getMappedRange()), lw, mc.h, lh, mc.row / 4, hdr, night); b.destroy(); return exposure;
    },
    async capture() {
      const tex = target(g, 'still', W, H, 'rgba8unorm', T.target | T.copySrc), row = Math.ceil(W * 4 / 256) * 256, b = dev.createBuffer({ size: row * H, usage: U.copyDst | U.mapRead }), e = dev.createCommandEncoder();
      if (light1) light1.show(e, tex.createView(), frameGroup, true); else { const p = e.beginRenderPass({ colorAttachments: [{ view: tex.createView(), loadOp: 'clear', storeOp: 'store' }] }); stillPass.draw(p, frameGroup, t!.groups.still[0]); p.end(); } e.copyTextureToBuffer({ texture: tex }, { buffer: b, bytesPerRow: row }, [W, H]); g.queue.submit([e.finish()]); await b.mapAsync(1); const s = new Uint8Array(b.getMappedRange()), o = new Uint8ClampedArray(W * H * 4); for (let y = 0; y < H; y++) o.set(s.subarray(y * row, y * row + W * 4), y * W * 4); b.unmap(); b.destroy(); tex.destroy(); return { w: W, h: H, data: o };
    },
    chores, get riding() { return riding; }, set riding(on) { riding = on; },
    late, placed, solids, shapes, get enriched() { return enriched; }, enrich, get night() { return night; }, set night(on) { if (on !== night) { daylight(on); valid = false; } },
    lamps(list, count) { const n = Math.min(count, MAX_LAMPS); if (spots) { burning.set(list.subarray(0, n * 12)); burnt = n; } else { fu.set(list.subarray(0, n * 12), F.lamps); fu[F.night + 1] = n; } },
    project(p) { const c = m4.clip(clean, p); return { x: (c[0] / c[3] * 0.5 + 0.5) * onPage.w, y: (0.5 - c[1] / c[3] * 0.5) * onPage.h, visible: c[3] > 0.1 && Math.abs(c[0]) < c[3] * 1.05 && Math.abs(c[1]) < c[3] * 1.05, dist: c[3] }; },
    edges(list) { if (light1) write(g, finalU, 16, list); },
    stats: () => `${W}x${H} at ${Math.round(scale * 100)} % · gpu ${gpuMs.toFixed(1)} ms · cpu ${cpuMs.toFixed(1)} ms · ${terrain.patches} patches · ${scene.count} objects · ${lite ? `a picture in ${rhythm.every} of ${Math.round(1000 / rhythm.refresh)} refreshes · ` : ''}textures ${(bank.bytes() / 1048576).toFixed(0)} MB · ${g.adapter}`,
    destroy() { dev.destroy(); },
  };
  // over WebGL a program is not done before it has drawn once, and the page waits for it: better now than when the first of its kind comes round a bend
  const warm = scene.warm(); if (gl) { progress(0.98, 'Waxing the wheels'); await warm; } chores.gentle = files.quiet = true; progress(1, 'Ready'); return engine;
}

const expand = (d: Uint8Array, ch: number, to: number) => { const n = d.length / ch, o = new Uint8Array(n * to); for (let i = 0; i < n; i++) for (let c = 0; c < to; c++) o[i * to + c] = c < ch ? d[i * ch + c] : c === 3 ? 255 : 0; return o; };
const pair = (d: Uint8Array, ch: number) => { const n = d.length / ch, o = new Uint8Array(n * 2); for (let i = 0; i < n; i++) { o[i * 2] = d[i * ch]; o[i * 2 + 1] = d[i * ch + (ch > 1 ? 1 : 0)]; } return o; };
function arrayOf(g: Gpu, px: number[][], srgb: boolean) {
  const t = g.device.createTexture({ size: [1, 1, px.length], format: srgb ? 'rgba8unorm-srgb' : 'rgba8unorm', usage: T.sampled | T.copyDst }); px.forEach((p, i) => g.queue.writeTexture({ texture: t, origin: [0, 0, i] }, new Uint8Array(p), { bytesPerRow: 4 }, [1, 1])); return t;
}
/** Exposure that brings the average of the last bloom level to a middle tone, with little freedom so that shade stays shade. */
function meter(px: Uint32Array, w: number, rows: number, h: number, stride: number, format: GPUTextureFormat, night: boolean): number {
  let sum = 0, n = 0; const all: number[] = [], f11 = (b: number, m: number) => { const e = b >> m, f = (b & ((1 << m) - 1)) / (1 << m); return e ? 2 ** (e - 15) * (1 + f) : f * 2 ** -14; }, f16 = (b: number) => { const e = (b >> 10) & 31, f = (b & 1023) / 1024; return e ? 2 ** (e - 15) * (1 + f) : f * 2 ** -14; };
  for (let y = 0; y < rows; y++) for (let x = 0; x < w; x++) {
    let r, g, b; if (format === 'rgba16float') { const a = px[y * stride + x * 2], c = px[y * stride + x * 2 + 1]; r = f16(a & 0xffff); g = f16(a >>> 16); b = f16(c & 0xffff); } else { const a = px[y * stride + x]; r = f11(a & 2047, 6); g = f11((a >> 11) & 2047, 6); b = f11(a >>> 22, 5); }
    const l = r * 0.2126 + g * 0.7152 + b * 0.0722, k = 1 - 0.5 * Math.abs(y / h - 0.6); sum += Math.log2(Math.min(l, 6) + 0.004) * k; n += k; all.push(l);
  }
  const e = 2 ** (sum / n); return night ? clamp(0.30 / e, 0.62, 2.0) : clamp(Math.min(EVENING.key / e, EVENING.calm / Math.max(1e-3, all.sort((a, b) => a - b)[Math.floor(all.length * 0.84)] ?? 0)), EVENING.least, EVENING.most);
}
