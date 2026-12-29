/** Ground that is painted once. Sun, land and road stay as they are, only the lens moves. So the light way paints what the ground is made of into a few square pictures around the lens,
 *  the rings, each more than twice as far out as the one before, with the shaders of the full way and everything they know. A picture wraps around: while the lens moves only the strips
 *  that come into it are painted, some ten thousand texels where the screen has a million pixels. Whoever draws the ground reads one place of two pictures instead of thirty, and lights it.
 *
 *  A ring is the ground seen from straight above. First picture: colour, and the share of the sun that hills and trees let through. Second one: which way the ground faces (x, z), what it
 *  is made of (`stuff`), and how much of the sky it sees. What stands in it depends on the place and the ring alone, never on where the lens was, or strips of different moments would not
 *  fit together. Whatever changes with the distance is added when it is drawn, so that nobody sees where one ring ends: straw on far fields, and close by the grain of stones and blades,
 *  which is finer than the finest ring (`grain`). What no ring holds, far hills and everything in the first picture after a jump, is worked out in the old way from middle colours (terrain.ts). */
import { type Gpu, type Res, type ScreenPass, type Slot, T, U, bind, buffer, layout, layoutEntry, mipCount, screenPass, write } from './gpu.ts';
import { GROUND_LIGHT, PAINTED } from './surface.ts';
import { GBUFFER } from './wgsl/gbuffer.ts';
import type { V3 } from './math.ts';

/** Texels along the side of a strip: rings move in steps of this, so that every smaller level of a strip comes out of the strip alone. */
export const STEP = 32, LEVELS = 4;
/** Metres a texel. Close to the lens a pixel is smaller, but there `grain` takes over; on the road, which one sees at a slant, more would be lost again in the reading. */
export const TEXELS: readonly number[] = [0.05, 0.11, 0.24, 0.53, 1.17];
/** How far ahead of the lens the middle of a ring lies, in parts of its width. A ring moves on when it is LEAD steps off its place, so that a trembling hand moves nothing, and shows only what lies SLACK steps within:
 *  the difference is the time a strip has to be painted. RIM: texels at its border that only a slanted look touches. */
const AHEAD = 0.36, LEAD = 0.65, SLACK = 1.1, RIM = 24;

/* ---------- where the rings lie, and what of them is missing ---------- */

/** A piece of a ring in texels, counted from the middle of the world: from the first one up to the one after the last. */
export interface Strip { ring: number; x0: number; z0: number; x1: number; z1: number }
export interface Field {
  /** The lens is here now and looks there. */ place(eye: V3, ahead: V3): void;
  /** What to paint next, about `most` texels of it at the largest level. Whoever asks has to paint it. */ next(most: number): Strip[];
  /** Texels that are not there yet. */ readonly missing: number;
  /** What can be shown of each ring, in metres: middle x and z, half the width x and z; below zero: nothing. It moves with the lens and not in steps. */ readonly use: Float32Array;
  /** Nothing that was painted holds any more. */ forget(): void;
}
export function createField(size: number, texels = TEXELS): Field {
  const n = size / STEP, use = new Float32Array(texels.length * 4), look: V3 = [0, 0, 1], at: V3 = [0, 0, 0], rings = texels.map(t => ({ t, b: t * STEP, /** Window that is wanted, in steps. */ ox: 0, oz: 0, /** What there is of it. */ x0: 0, z0: 0, x1: 0, z1: 0 }));
  const empty = (r: (typeof rings)[0]) => r.x1 <= r.x0 || r.z1 <= r.z0, follow = (o: number, w: number) => (Math.abs(o - w) <= LEAD ? o : Math.round(w));
  /** One side of what can be shown: `c` its middle if all were there, a to b what there is of it, in steps. */
  const side = (at: number, c: number, half: number, rim: number, a: number, b: number) => { const lo = Math.max(c - half, a + rim), hi = Math.min(c + half, b - rim); use[at] = (lo + hi) / 2; use[at + 2] = (hi - lo) / 2; };
  const show = (): void => {
    const flat = Math.max(Math.hypot(look[0], look[2]), 0.35); for (let k = 0; k < rings.length; k++) {
      const r = rings[k], rim = RIM * r.t, half = ((n / 2 - SLACK) * STEP - RIM) * r.t, go = AHEAD * size * r.t / flat; side(k * 4, at[0] + look[0] * go, half, rim, r.x0 * r.b, r.x1 * r.b); side(k * 4 + 1, at[2] + look[2] * go, half, rim, r.z0 * r.b, r.z1 * r.b); if (empty(r)) use[k * 4 + 2] = use[k * 4 + 3] = -1;
    }
  };
  return {
    use, get missing() { let m = 0; for (const r of rings) m += n * n - (empty(r) ? 0 : (r.x1 - r.x0) * (r.z1 - r.z0)); return m * STEP * STEP; },
    place(eye, ahead) {
      at[0] = eye[0]; at[1] = eye[1]; at[2] = eye[2]; look[0] = ahead[0]; look[1] = ahead[1]; look[2] = ahead[2]; const flat = Math.max(Math.hypot(ahead[0], ahead[2]), 0.35);
      for (const r of rings) {
        const go = AHEAD * size * r.t / flat; r.ox = follow(r.ox, (eye[0] + ahead[0] * go) / r.b - n / 2); r.oz = follow(r.oz, (eye[2] + ahead[2] * go) / r.b - n / 2);
        r.x0 = Math.max(r.x0, r.ox); r.z0 = Math.max(r.z0, r.oz); r.x1 = Math.min(r.x1, r.ox + n); r.z1 = Math.min(r.z1, r.oz + n);
      } show();
    },
    next(most) {
      const out: Strip[] = []; let left = most / (STEP * STEP);
      rings.forEach((r, k) => {
        // nothing there: it grows out of a line below the lens, across the way one looks
        if (empty(r)) { const along = Math.abs(look[0]) > Math.abs(look[2]), line = (o: number, v: number) => Math.min(o + n, Math.max(o, Math.round(v / r.b))); r.x0 = r.ox; r.x1 = r.ox + n; r.z0 = r.oz; r.z1 = r.oz + n; if (along) r.x0 = r.x1 = line(r.ox, at[0]); else r.z0 = r.z1 = line(r.oz, at[2]); }
        for (;;) {
          // what lies ahead first
          const gaps = [r.ox + n - r.x1, r.x0 - r.ox, r.oz + n - r.z1, r.z0 - r.oz], worth = [look[0], -look[0], look[2], -look[2]]; let side = -1; for (let i = 0; i < 4; i++) if (gaps[i] > 0 && (side < 0 || worth[i] > worth[side])) side = i;
          if (side < 0) return; const long = side < 2 ? r.z1 - r.z0 : r.x1 - r.x0, wide = Math.min(gaps[side], Math.floor(left / long)); if (wide < 1) return; left -= wide * long;
          const s = { ring: k, x0: r.x0, z0: r.z0, x1: r.x1, z1: r.z1 }; if (side === 0) { s.x0 = r.x1; s.x1 = r.x1 += wide; } else if (side === 1) { s.x1 = r.x0; s.x0 = r.x0 -= wide; } else if (side === 2) { s.z0 = r.z1; s.z1 = r.z1 += wide; } else { s.z1 = r.z0; s.z0 = r.z0 -= wide; }
          s.x0 *= STEP; s.z0 *= STEP; s.x1 *= STEP; s.z1 *= STEP; out.push(s);
        }
      }); show(); return out;
    },
    forget() { for (const r of rings) r.x1 = r.x0 = r.z1 = r.z0 = 0; show(); },
  };
}
/** Cuts a strip where its picture wraps around. `x`, `z`: its first texel in the world, `px`, `pz`: where that lies in the picture. */
export function pieces(s: Strip, size: number): { x: number; z: number; w: number; h: number; px: number; pz: number }[] {
  const out = [], cut = (a: number, b: number) => { const o: [number, number][] = []; while (a < b) { const e = Math.min(b, (Math.floor(a / size) + 1) * size); o.push([a, e - a]); a = e; } return o; }, wrap = (v: number) => ((v % size) + size) % size;
  for (const [z, h] of cut(s.z0, s.z1)) for (const [x, w] of cut(s.x0, s.x1)) out.push({ x, z, w, h, px: wrap(x), pz: wrap(z) }); return out;
}

/* ---------- shaders ---------- */

const COUNT = TEXELS.length;
/** What a ring is painted as, because the distance it is seen from is not known then: strength of the bumps, how far the scrub greys the fields, how much the tufts of standing grass show, and metres a pixel there.
 *  It comes to the painter as `view.look`. `view.rect`: the strip in metres; `view.more`: 1 where cracks are painted (close by they are drawn, and sharp), number of the ring, level of the heights, and how much coarser rock is painted on walls. ROCK: metres; what is finer than that is drawn from the side. */
const ROCK = 0.35, LOOK = [[1, 0, 0.6, 0.04], [1, 0.25, 1, 0.06], [1, 0.6, 0.85, 0.11], [0.6, 0.9, 0.55, 0.2], [0.15, 1, 0.3, 0.4]];
/** How much of a wall it is for the painter, 0..1, by how far the ground looks up. Whoever draws begins earlier (`rocky`), so that the strata are rather there twice than not at all. */
const WALL = 'fn wall(up: f32) -> f32 { return smoothstep(0.72, 0.62, up); }\n';
/** What asks for the distance in `cover` of wgsl/gbuffer.ts, and what the painter has instead. */
const SWAPS: [string, string][] = [
  [GBUFFER, PAINTED + WALL], ['struct View { viewProj: mat4x4f, opts: vec4f }', 'struct View { viewProj: mat4x4f, opts: vec4f, rect: vec4f, look: vec4f, more: vec4f }'],
  ['let near = 1.0 - smoothstep(180.0, 420.0, dist);', 'let near = view.look.x;'], ['let far = smoothstep(25.0, 130.0, dist);', 'let far = view.look.y;'], ['smoothstep(5.0, 20.0, dist)', 'view.look.z'],
  ['let px = dist * frame.lens.y * 2.0 * frame.res.w / sqrt(max(0.1, abs(dot(base, normalize(frame.cam.xyz - wp)))));', 'let px = view.look.w;'],
  // walls are stretched when they are seen from above: what is finer than ROCK there is drawn from the side
  ['let tx = tile(3, wp.zy, gx.zy, gy.zy); let tz = tile(3, wp.xy, gx.xy, gy.xy);', 'let wide = mix(1.0, view.more.w, wall(base.y)); let tx = tile(3, wp.zy, gx.zy * wide, gy.zy * wide); let tz = tile(3, wp.xy, gx.xy * wide, gy.xy * wide);'],
  // straw comes when it is drawn, and so does the rest of what stems do with the light
  ['  col = mix(col, straw, grass * far * 0.85);\n', ''], ['o.trans = grass * mix(0.35, 0.8, far) * c.r;', 'o.trans = grass * c.r;'],
];
/** Rewrites a shader of the full way for the painter: other targets, and nothing that depends on the lens. It has to say itself where it is (`here`). Throws when one of the places has changed. */
export function painter(code: string, more: readonly [string, string][] = []): string { for (const [a, b] of [...SWAPS, ...more]) { if (!code.includes(a)) throw new Error(`the ground has changed, see rings.ts: ${a.trim().slice(0, 90)}`); code = code.replace(a, () => b); } return code; }

/** The rings come after what the painter of the road has in its own group at the same places: a texture unit that still holds them must not be read while they are painted. */
export const RING_SLOTS: Slot[] = ['uniform', 'tex', 'tex', 'array', 'array', 'array'];
/** Middle colours of the tiles, in linear light: what is left of them far away, and where there is no ring (yet). tests/engine/rings.test.ts compares them with the files. */
export const MIDDLE = { drygrass: [0.3039, 0.1883, 0.0780], scrub: [0.2147, 0.1332, 0.0661], dirt: [0.2877, 0.1684, 0.0805], rock: [0.4331, 0.2887, 0.1500], sand: [0.5510, 0.4139, 0.2459], gravel: [0.3050, 0.2466, 0.1745], asphalt: [0.1219, 0.1170, 0.1069] } as const;
const v3f = (c: readonly number[]) => `vec3f(${c.map(v => v.toFixed(4)).join(', ')})`, faded = (c: readonly number[]) => { const l = c[0] * 0.2126 + c[1] * 0.7152 + c[2] * 0.0722; return c.map(v => l + (v - l) * 0.86); };
/** How much brighter straw is than the thatch between its stems, for both of its colours in cover(). */
const STRAW = [[0.300, 0.250, 0.126], [0.430, 0.372, 0.208]].map(c => { const thatch = faded(MIDDLE.drygrass.map((v, i) => v * [0.93, 1.10, 1.15][i])); return v3f(faded(c).map((v, i) => v / thatch[i])); });
/** Group 3 of road and land in the light way, and how a place is looked up. */
export const RINGS = /* wgsl */`
struct Ring { mid: vec2f, half: vec2f, per: f32, soft: f32, most: f32, none: f32 }           // what can be shown of it, one through its width, one through the width of the border, one through the square of the longest pixel
struct Rings { ring: array<Ring, ${COUNT}>, bridge: vec4f, deck: vec4f }                              // bridge: its beginning x z, sine and cosine of its way; deck: length, half the width, height at the beginning, slope
@group(3) @binding(0) var<uniform> rings: Rings;
@group(3) @binding(3) var ringC: texture_2d_array<f32>;
@group(3) @binding(4) var ringM: texture_2d_array<f32>;
@group(3) @binding(1) var grainRoad: texture_2d<f32>;              // way it faces x y, brightness (see bright), roughness
@group(3) @binding(5) var grainLand: texture_2d_array<f32>;       // the same of blades, soil, rock, gravel and sand
@group(3) @binding(2) var crackTex: texture_2d<f32>;
struct Ground { c: vec4f, m: vec4f, fine: f32, left: f32 }          // both pictures, the share of the finest ring in them, and the share for which there is no ring
fn ground(x: vec2f, gx: vec2f, gy: vec2f, both: bool) -> Ground {
  var g = Ground(vec4f(0.0), vec4f(0.0), 0.0, 1.0); let long = max(dot(gx, gx), dot(gy, gy));
  for (var k = 0; k < ${COUNT}; k++) {
    let r = rings.ring[k]; let q = r.half - abs(x - r.mid); let w = sat(min(q.x, q.y) * r.soft) * sat(2.0 - long * r.most) * g.left; if (w <= 0.002) { continue; }
    let uv = x * r.per; let a = gx * r.per; let b = gy * r.per; g.c += textureSampleGrad(ringC, sAniso, uv, k, a, b) * w; if (both) { g.m += textureSampleGrad(ringM, sAniso, uv, k, a, b) * w; }
    if (k == 0) { g.fine = w; } g.left -= w; if (g.left < 0.004) { g.left = 0.0; break; }
  }
  return g;
}
fn bright(g: f32) -> f32 { return 3.0 * g; }                        // a third is as bright as all around; not coded as a root, because pictures are averaged when they are read
struct Stuff { n: vec3f, rough: f32, grass: f32, open: f32 }
fn stuff(m: vec4f) -> Stuff { let q = (m.xy - 0.50196) / 0.498; return Stuff(vec3f(q.x, sqrt(max(0.02, 1.0 - dot(q, q))), q.y), select(clamp(1.0 - (0.5 - m.z) / 0.3, 0.15, 0.93), mix(0.93, 0.75, sat(m.z * 5.0 - 2.5)), m.z > 0.5), sat(m.z * 2.0 - 1.0), m.w); }            // thatch is as rough as its tile
// steep, bright and without grass: rock
fn rocky(up: f32, grass: f32, col: vec3f) -> f32 { return smoothstep(0.82, 0.72, up) * sat(1.0 - grass * 6.0) * smoothstep(0.18, 0.25, luma(col)); }
// which grain flat land has, by what grows there and how bright it is, and how much of it: wet sand is smooth
fn grainOf(grass: f32, col: vec3f) -> i32 { return select(select(1, 4, luma(col) > 0.33), 0, grass > 0.12); }
fn grainy(rough: f32) -> f32 { return smoothstep(0.3, 0.6, rough); }
// fields look like straw from afar. big, mid: as in cover()
fn strawy(big: f32, mid: f32) -> vec3f { return mix(${STRAW[0]}, ${STRAW[1]}, big) * mix(0.80, 1.14, mid); }
${Object.entries(MIDDLE).map(([k, c]) => `const OF_${k.toUpperCase()} = ${v3f(c)};`).join(' ')}
`;

/* ---------- pictures made while loading ---------- */

/** Kinds of the tiles (TILE in wgsl/gbuffer.ts) whose grain is seen close by: thatch, soil, rock, gravel, sand. */
const KINDS = [0, 2, 3, 5, 4], /** Level of a tile with texels of this size. */ blurAt = (width: number, metres: number, size: number) => Math.max(0, Math.log2(size * width / metres));
const TILE_METRES = [3, 4, 3, 6, 3, 2, 3];
/** One level of a picture out of another one: the same smaller, or its grain, which is what a ring does not show: brightness in parts of that of a ring's texel, and bumps finer than that. Where the grain is
 *  as coarse as a texel nothing is left of it, so it ends by itself where the ring is sharp enough. `own`: the ring does not tell how the ground faces (the road is flat), so all of the bumps stay. */
const MAKE = (flat: boolean, grain: boolean) => /* wgsl */`
struct Make { layer: f32, lod: f32, blur: f32, own: f32 }
@group(0) @binding(0) var a: texture_2d${flat ? '' : '_array'}<f32>;
@group(0) @binding(1) var s: sampler;
@group(0) @binding(2) var<uniform> make: Make;
${grain ? `@group(0) @binding(3) var n: texture_2d${flat ? '' : '_array'}<f32>;` : ''}
fn see(uv: vec2f, lod: f32) -> vec4f { return textureSampleLevel(a, s, uv, ${flat ? '' : 'i32(make.layer), '}lod); }
fn light(uv: vec2f, lod: f32) -> f32 { let c = see(uv, lod); return dot(c.rgb, vec3f(0.2126, 0.7152, 0.0722)) * mix(0.55, 1.0, smoothstep(-0.1, 0.5, c.a)); }          // and dark between the stones
${grain ? `fn way(uv: vec2f, lod: f32) -> vec3f { return textureSampleLevel(n, s, uv, ${flat ? '' : 'i32(make.layer), '}lod).xyz; }` : ''}
@fragment fn fs(i: FS) -> @location(0) vec4f {
  ${grain ? `let b = max(make.lod, make.blur); let o = exp2(b) / vec2f(textureDimensions(a).xy) * 0.35; var m = 0.0; var wide = vec2f(0.0);
  for (var k = 0; k < 4; k++) { let q = i.uv + o * vec2f(f32(k & 1) * 2.0 - 1.0, f32(k >> 1u) * 2.0 - 1.0); m += light(q, b) * 0.25; wide += way(q, b).xy * 0.25; }
  let e = way(i.uv, make.lod); return vec4f(clamp(mix(e.xy - wide + 0.50196, e.xy, make.own), vec2f(0.0), vec2f(1.0)), clamp(light(i.uv, make.lod) / max(m, 1e-3) / 3.0, 0.0, 1.0), e.z);` : 'return see(i.uv, make.lod);'}
}`;
interface Job { pass: ScreenPass; into: GPUTexture; layer: number; level: number; with: Res[]; more: Res[]; what: number[] }
/** All in one go: each job has its place in one uniform buffer. */
function make(g: Gpu, jobs: Job[]): void {
  const data = new Float32Array(jobs.length * 64); jobs.forEach((j, i) => data.set(j.what, i * 64)); const ub = buffer(g, 'making', data, U.uniform), enc = g.device.createCommandEncoder({ label: 'making' });
  jobs.forEach((j, i) => { const p = enc.beginRenderPass({ colorAttachments: [{ view: j.into.createView({ dimension: '2d', baseMipLevel: j.level, mipLevelCount: 1, baseArrayLayer: j.layer, arrayLayerCount: 1 }), loadOp: 'clear', storeOp: 'store' }] }); j.pass.draw(p, j.pass.bind([...j.with, { buffer: ub, offset: i * 256, size: 16 }, ...j.more])); p.end(); });
  g.queue.submit([enc.finish()]); void g.queue.onSubmittedWorkDone().then(() => ub.destroy(), () => { /* nothing is left to give back */ });
}

/* ---------- painting ---------- */

export interface GroundTiles { tilesA: GPUTexture; tilesN: GPUTexture; asphaltA: GPUTexture; asphaltN: GPUTexture; cracks: GPUTexture }
export interface Rings {
  /** What the painter needs of the tiles: no finer than the finest ring. The large ones are gone. */ readonly tiles: GroundTiles;
  /** Group 3 of whoever draws the ground, and group 1 of whoever paints it. */ readonly layout: GPUBindGroupLayout; readonly group: GPUBindGroup; readonly strip: GPUBindGroupLayout; readonly targets: GPUColorTargetState[];
  /** Shaders: group 3 with `ground` and `groundLight` for whoever draws, and the rewriting for whoever paints. They come along here because the file they are in needs the land first. */ readonly light: string; readonly painter: typeof painter;
  /** Paints what is missing for this lens. `draw` puts the ground into the open pass: x0, z0, x1, z1 in metres, group 1 is bound. */
  paint(enc: GPUCommandEncoder, eye: V3, ahead: V3, dt: number, draw: (p: GPURenderPassEncoder, x0: number, z0: number, x1: number, z1: number) => void): void;
  /** Compiles a pipeline of a painter. */ pipe(d: GPURenderPipelineDescriptor): { it: GPURenderPipeline | null };
  /** Waits for them. Where a card does not take one or cannot draw both pictures at once there are no rings, and all ground is drawn as what no ring holds: plainer, but there. */ ready(): Promise<void>;
  /** The next picture paints everything, however long it takes. For stills. */ rush(): void;
  /** Everything is painted anew: the light has changed. */ forget(): void;
  /** Texels painted for the last picture, all levels together, and how many are missing. */ readonly painted: number; readonly missing: number; readonly field: Field;
}
/** Texels of the largest level that one picture may paint: two strips while one rides, twice as many where a picture lasts twice as long; and much more after a jump, when nearly all is missing and the picture
 *  fades in anyway. `dt`: seconds since the picture before. */
export const budget = (missing: number, dt: number): number => (missing > 300e3 ? 420e3 : Math.min(110e3, Math.max(55e3, 3.3e6 * dt)));
const SLOT = 256;

export function createRings(g: Gpu, size: number, big: GroundTiles, bridge: { s0: number; s1: number; x: number; y: number; z: number; yaw: number; pitch: number } | undefined): Rings {
  const D = g.device, smooth = D.createSampler({ addressModeU: 'repeat', addressModeV: 'repeat', minFilter: 'linear', magFilter: 'linear', mipmapFilter: 'linear' }), jobs: Job[] = [], tex = (label: string, w: number, h: number, layers: number, format: GPUTextureFormat, levels: number, kept = false) => D.createTexture({ label, size: [w, h, layers], format, usage: T.sampled | T.target, mipLevelCount: levels, kept } as GPUTextureDescriptor);          // the last one is for gl/device.ts
  // small tiles for the painter
  const passes = new Map<string, ScreenPass>(), way = (flat: boolean, grain: boolean, format: GPUTextureFormat) => { const key = `${flat} ${grain} ${format}`; let p = passes.get(key); if (!p) passes.set(key, p = screenPass(g, grain ? 'grain' : 'smaller', MAKE(flat, grain), [format], [flat ? 'tex' : 'array', 'samp', 'uniform', ...(grain ? [flat ? 'tex' : 'array'] as const : [])])); return p; };
  const seen = (t: GPUTexture, layers: number) => (layers > 1 ? t.createView({ dimension: '2d-array' }) : t.createView()), SMALL = 128, small = (t: GPUTexture, srgb: boolean, layers: number) => {
    const skip = Math.max(0, Math.round(Math.log2(t.width / SMALL))); if (!skip) return t; const w = t.width >> skip, format = srgb ? 'rgba8unorm-srgb' : 'rgba8unorm', out = tex(`${t.label} small`, w, t.height >> skip, layers, format, mipCount(w, w));
    for (let l = 0; l < layers; l++) for (let m = 0; m < out.mipLevelCount; m++) jobs.push({ pass: way(layers === 1, false, format), into: out, layer: l, level: m, with: [seen(t, layers), smooth], more: [], what: [l, m + skip, 0, 0] }); return out;
  };
  const tiles: GroundTiles = { tilesA: small(big.tilesA, true, 6), tilesN: small(big.tilesN, false, 6), asphaltA: small(big.asphaltA, true, 1), asphaltN: small(big.asphaltN, false, 1), cracks: big.cracks };
  // and the grain of the large ones
  const grains = (label: string, a: GPUTexture, n: GPUTexture, kinds: number[] | null) => {
    const w = a.width, out = tex(label, w, a.height, kinds?.length ?? 1, 'rgba8unorm', mipCount(w, a.height)), from = 7;
    (kinds ?? [0]).forEach((k, l) => { for (let m = 0; m < out.mipLevelCount; m++) jobs.push({ pass: way(!kinds, true, 'rgba8unorm'), into: out, layer: l, level: m, with: [seen(a, kinds ? from : 1), smooth], more: [seen(n, kinds ? from : 1)], what: [k, m, blurAt(w, kinds ? TILE_METRES[k] : 3, k === 3 ? ROCK : TEXELS[0]), kinds ? 0 : 1] }); }); return out;
  }, road = grains('grain of the road', big.asphaltA, big.asphaltN, null), land = grains('grain of the land', big.tilesA, big.tilesN, KINDS);
  make(g, jobs); for (const k of ['tilesA', 'tilesN', 'asphaltA', 'asphaltN'] as const) if (tiles[k] !== big[k]) void g.queue.onSubmittedWorkDone().then(() => big[k].destroy(), () => { /* gone with everything else */ });

  const colours = tex('ring colours', size, size, COUNT, 'rgba8unorm-srgb', LEVELS, true), kinds = tex('ring stuff', size, size, COUNT, 'rgba8unorm', LEVELS, true), view = (t: GPUTexture, layer: number, level: number) => t.createView({ dimension: '2d', baseMipLevel: level, mipLevelCount: 1, baseArrayLayer: layer, arrayLayerCount: 1 });
  const views = TEXELS.map((_, k) => Array.from({ length: LEVELS }, (_, m) => [view(colours, k, m), view(kinds, k, m)] as const)), field = createField(size);
  const ru = new Float32Array(COUNT * 8 + 8), rb = buffer(g, 'rings', ru.byteLength, U.uniform), own = D.createBindGroupLayout({ label: 'rings', entries: RING_SLOTS.map((s, i) => layoutEntry(s, i, i ? 2 : 3)) }), group = bind(g, own, [rb, road, big.cracks, ...[colours, kinds, land].map(t => t.createView({ dimension: '2d-array' }))], 'rings');
  TEXELS.forEach((t, k) => ru.set([1 / (size * t), 1 / (size * t * 0.055), 1 / (48 * t) ** 2, 0], k * 8 + 4)); if (bridge && bridge.s1 > bridge.s0) ru.set([bridge.x, bridge.z, Math.sin(bridge.yaw), Math.cos(bridge.yaw), bridge.s1 - bridge.s0, 5.5, bridge.y, Math.tan(bridge.pitch)], COUNT * 8);
  const strip = layout(g, 'strip', ['uniform'], 1 | 2), SLOTS = COUNT * 16, /** The first place stays empty, so that all are bound in the same way. */ su = new Float32Array((SLOTS + 1) * SLOT / 4), sb = buffer(g, 'strips', su.byteLength, U.uniform), slots = Array.from({ length: SLOTS }, (_, i) => bind(g, strip, [{ buffer: sb, offset: (i + 1) * SLOT, size: 128 }], 'strip'));
  let painted = 0, all = false, off = ''; const pipes: Promise<unknown>[] = []; if (g.gl && !g.gl.both(views[0][0][0], views[0][0][1])) off = 'two pictures at once cannot be drawn';
  return {
    light: GROUND_LIGHT + RINGS, painter, tiles, layout: own, group, strip, targets: [{ format: 'rgba8unorm-srgb' }, { format: 'rgba8unorm' }], field, get painted() { return painted; }, get missing() { return field.missing; }, rush() { all = true; }, forget() { field.forget(); },
    pipe(d) { const p = { it: null as GPURenderPipeline | null }; pipes.push(D.createRenderPipelineAsync(d).then(x => { p.it = x; }, e => { off ||= String(e); })); return p; }, async ready() { await Promise.all(pipes); if (off) { console.warn('the ground goes without its rings:', off); field.forget(); } },
    paint(enc, eye, ahead, dt, draw) {
      painted = 0; if (off) { for (let k = 0; k < COUNT; k++) ru[k * 8 + 2] = -1; write(g, rb, 0, ru); return; }
      field.place(eye, ahead); const missing = field.missing, strips = missing ? field.next(all ? Infinity : budget(missing, dt)) : [], list: { ring: number; px: number; pz: number; w: number; h: number; at: [number, number, number, number]; slot: number }[] = []; all = false;
      for (const s of strips) for (const q of pieces(s, size)) {
        const t = TEXELS[s.ring], x0 = q.x * t, z0 = q.z * t, W = q.w * t, H = q.h * t, i = list.length, o = (i + 1) * SLOT / 4; painted += q.w * q.h * 1.328;
        // from straight above: rows from north to south, as the maps lie
        su.set([2 / W, 0, 0, 0, 0, 0, 0, 0, 0, -2 / H, 0, 0, -2 * x0 / W - 1, 2 * z0 / H + 1, 0.5, 1, 0, 0, 0, 0, x0, z0, x0 + W, z0 + H, ...LOOK[s.ring], s.ring ? 1 : 0, s.ring, Math.min(3, Math.max(0, s.ring - 1)), Math.max(1, ROCK / t)], o); list.push({ ring: s.ring, px: q.px, pz: q.pz, w: q.w, h: q.h, at: [x0, z0, x0 + W, z0 + H], slot: i });
      }
      if (list.length) write(g, sb, 0, su, (list.length + 1) * SLOT);
      if (list.length) for (let k = 0; k < COUNT; k++) { const mine = list.filter(q => q.ring === k); if (mine.length) for (let m = 0; m < LEVELS; m++) {
        const p = enc.beginRenderPass({ label: 'rings', colorAttachments: views[k][m].map(view => ({ view, loadOp: 'load' as const, storeOp: 'store' as const })) }); for (const q of mine) { p.setViewport(q.px >> m, q.pz >> m, q.w >> m, q.h >> m, 0, 1); p.setBindGroup(1, slots[q.slot]); draw(p, ...q.at); } p.end();
      } }
      for (let k = 0; k < COUNT; k++) for (let i = 0; i < 4; i++) ru[k * 8 + i] = field.use[k * 4 + i]; write(g, rb, 0, ru);
    },
  };
}
