/** How surfaces reach the screen. Two ways:
 *  - the full way writes what a surface is made of into several pictures and lights them afterwards, with history, shafts of light and blur;
 *  - the light way, for tablets and weak graphics chips, lights every surface as it is drawn, straight into one small picture that the
 *    hardware smooths (four samples per pixel). Tile-based chips love it: hardly any memory traffic.
 *  The shaders are written once. For the light way `patch` swaps the few functions that differ. */
import { type Gpu, type Res, type Slot, bind, dataTexture, layout } from './gpu.ts';
import { SKY } from './wgsl/common.ts';
import { BLENDED, GBUFFER, G_FORMATS } from './wgsl/gbuffer.ts';
import { BRDF, LAMPS, SHADE } from './wgsl/light.ts';
import { GROUND_SHADE, SHADE_SLOTS, shaded } from './shade.ts';
import { EVENING } from './evening.ts';

export interface Surface {
  readonly lite: boolean;
  /** Shadows of what stands still come from files, the shadow maps hold only what moves: the light way with shade.ts. */ readonly baked: boolean;
  /** Group 0 of whatever is lit or blended; road and terrain have so many textures of their own that they get a shorter one. */
  readonly layout: GPUBindGroupLayout; readonly ground: GPUBindGroupLayout;
  readonly opaque: GPUColorTargetState[]; readonly formats: GPUTextureFormat[];
  blended(blend: GPUBlendState): GPUColorTargetState[];
  /** For what is drawn over everything, without motion. */
  last(blend: GPUBlendState): GPUColorTargetState[];
  /** `soft`: edges of leaves and grass spread over the samples of a pixel. */
  samples(soft?: boolean): { multisample?: GPUMultisampleState };
}

export const LITE_FORMAT: GPUTextureFormat = 'rgba8unorm', SAMPLES = 4;
/** What the lit passes of the light way see besides the frame: shadows, sky, baked sun; objects also the land's shade and the sky picture. */
const EXTRA: Slot[] = ['depth-array', 'samp-cmp', 'tex', 'tex'], MORE: Slot[] = ['tex', 'tex'], BASE: Slot[] = ['uniform', 'samp', 'samp', 'tex'];

export function createSurface(g: Gpu, lite: boolean, frameLayout: GPUBindGroupLayout, baked = false): Surface {
  if (!lite) return {
    lite, baked: false, layout: frameLayout, ground: frameLayout, formats: G_FORMATS, opaque: G_FORMATS.map(format => ({ format })),
    blended: blend => [{ format: g.hdr, blend }, { format: 'rg16float' }], last: blend => [{ format: g.hdr, blend }], samples: () => ({}),
  };
  const one = (blend?: GPUBlendState): GPUColorTargetState[] => [{ format: LITE_FORMAT, blend }], own = baked ? SHADE_SLOTS : [];
  return {
    lite, baked, layout: layout(g, 'lit frame', [...BASE, ...EXTRA, ...own, ...MORE], 1 | 2), ground: layout(g, 'lit ground', [...BASE, ...EXTRA, ...own], 1 | 2), formats: [LITE_FORMAT], opaque: one(), blended: one, last: one,
    samples: soft => ({ multisample: { count: SAMPLES, alphaToCoverageEnabled: !!soft } }),
  };
}
export const litGroups = (g: Gpu, s: Surface, base: Res[], extra: Res[], more: Res[]) => ({ lit: bind(g, s.layout, [...base, ...extra, ...more], 'lit frame'), ground: bind(g, s.ground, [...base, ...extra], 'lit ground') });

/* ---------- the light way in WGSL ---------- */

/** Gives the functions of a snippet names of their own, so that they never meet those of the shader around it. */
function own(code: string): string {
  const names = [...new Set([...code.matchAll(/\bfn (\w+)\(/g)].map(m => m[1]))]; return code.replace(new RegExp(`\\b(${names.join('|')})\\(`, 'g'), 'z_$1(');
}
const MODELS = GBUFFER.split('\n').find(l => l.startsWith('const M_STANDARD'))!, NORMAL = GBUFFER.split('\n').find(l => l.startsWith('fn tangentNormal'))!;
const sky = SKY.replaceAll('skyLut', 'zSky').replace(/fn cloudUv[^\n]*\n/, '').replace(/fn hg[^\n]*\n/, '');
const ENCODE = `// tone curve that keeps edges between dark and bright soft when the samples of a pixel are averaged; undone in the last pass
fn lenc(c: vec3f) -> vec3f { let k = max(c, vec3f(0.0)) * frame.lens.w; return sqrt(k / (1.0 + k)); }`;

const lit = (ground: boolean) => `
${MODELS}
@group(0) @binding(4) var zShadow: texture_depth_2d_array;
@group(0) @binding(5) var zCompare: sampler_comparison;
@group(0) @binding(6) var zSky: texture_2d<f32>;
@group(0) @binding(7) var zSunvis: texture_2d<f32>;
${ground ? '' : '@group(0) @binding(8) var zLand: texture_2d<f32>;\n@group(0) @binding(9) var zPano: texture_2d<f32>;'}
struct GOut { @location(0) c: vec4f }
${ENCODE}
${own(`${sky}${BRDF}
fn reflected(d: vec3f, rough: f32) -> vec3f { ${ground
    ? 'return skyRadiance(normalize(vec3f(d.x, max(d.y, 0.02), d.z)));'
    : 'return textureSampleLevel(zPano, sAniso, vec2f(atan2(d.x, -d.z) / (2.0 * PI) + 0.5, acos(clamp(d.y, -1.0, 1.0)) / PI), sqrt(rough) * 6.5).rgb;'} }
${SHADE}${LAMPS}
fn sunAt(p: vec3f, n: vec3f, d: f32) -> f32 {
  let c = select(1, 0, d < frame.splits.x); let t = frame.texel[c]; let q = frame.shadow[c] * vec4f(p + n * t * 1.9 + frame.sun.xyz * t * 0.6, 1.0); let uv = q.xy * vec2f(0.5, -0.5) + 0.5; let z = q.z - t * 0.8 / frame.misc.x; let o = 0.8 / f32(textureDimensions(zShadow).x);
  return 0.25 * (textureSampleCompareLevel(zShadow, zCompare, uv + vec2f(-o, -0.4 * o), c, z) + textureSampleCompareLevel(zShadow, zCompare, uv + vec2f(0.4 * o, -o), c, z) + textureSampleCompareLevel(zShadow, zCompare, uv + vec2f(o, 0.4 * o), c, z) + textureSampleCompareLevel(zShadow, zCompare, uv + vec2f(-0.4 * o, o), c, z));
}
fn radiance(p: vec3f, albedo: vec3f, ao: f32, n: vec3f, rough: f32, mat: vec4f) -> vec3f {
  let to = frame.cam.xyz - p; let d = length(to); let v = to / d; let model = mat.z; let leaf = model == M_FOLIAGE; let nl0 = dot(n, frame.sun.xyz);
  let uv = p.xz / 4096.0 + 0.5; let near = max(abs(p.x), abs(p.z)) < 2046.0; var land = vec4f(1.0, 0.0, 0.0, 0.0); var vis = 1.0; if (near) { land = textureSampleLevel(${ground ? 'lightTex' : 'zLand'}, sLinear, uv, 0.0); vis = textureSampleLevel(zSunvis, sLinear, uv, 0.0).r; }
  let shade_ = 1.0 - 0.8 * select(land.g, 0.0, leaf); let open = select(land.r, 1.0, leaf);
  if (vis > 0.01 && (nl0 > -0.6 || mat.y > 0.0 || model == M_CLOTH)) { if (d < frame.splits.y) { vis *= mix(sunAt(p, select(n, frame.sun.xyz, leaf || model == M_GRASS), d), shade_, smoothstep(frame.splits.y * 0.8, frame.splits.y, d)); } else { vis *= shade_; } }
  // far away the hollows between leaves and stems are finer than a pixel
  let around = shIrradiance(n) * mix(0.25, 1.0, open) * mix(1.0, 0.62, land.g) + frame.ground.rgb * mix(0.35, 1.0, vis) * (0.5 - 0.45 * n.y);
  let c = shade(Lit(n, v, albedo, max(rough, 0.05), mat.x, mat.y, model, vis, ao, mix(1.0, ao, 0.35), around, open)) + lampLight(p, n, v, albedo, rough, mat.x, mat.y) * max(ao, 0.35) + albedo * mat.w * frame.night.z;
  let t = airExtinction(frame.cam.y, p.y, d); return c * t + airLight(-v) * (1.0 - t);
}`)}
fn gOut(albedo: vec3f, ao: f32, n: vec3f, rough: f32, mat: vec4f, frag: vec4f, prev: vec4f) -> GOut {
  let q = frame.invViewProj * vec4f(frag.xy * frame.res.zw * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), max(frag.z, 1e-7), 1.0);
  return GOut(vec4f(lenc(z_radiance(q.xyz / q.w, albedo, ao, n, rough, mat)) + (ign(frag.xy, 0.0) - 0.5) / 255.0, 1.0));
}
fn cutAlpha(a: f32, mip: f32, frag: vec2f, keen: f32) -> f32 { let s = a * (1.0 + mip * keen); return sat((s - 0.45) / max(fwidth(s), 0.02) + 0.5); }
fn covered(o: GOut, a: f32) -> GOut { return GOut(vec4f(o.c.rgb, a)); }
${NORMAL}
`;
const LIT_OBJECT = lit(false), LIT_GROUND = lit(true);
export const LITE_BLENDED = `
struct Out { @location(0) c: vec4f }
// light has no cover at all; matter keeps its own colour however thin it gets
fn over(c: vec4f) -> vec4f { if (c.a <= 0.0) { return vec4f(lenc(c.rgb), 0.0); } let a = max(c.a, 1e-5); return vec4f(lenc(c.rgb / a) * c.a, c.a); }
fn put(c: vec4f, frag: vec4f, prev: vec4f) -> Out { return Out(over(c)); }
`;

/** The light way has no history that would average a dither away, but four samples in every pixel: two detail levels that change places share
 *  them, so that together they always cover all four, and soft edges of leaves take as many as they need. */
const SHARING = `struct Shared { @location(0) c: vec4f, @builtin(sample_mask) mask: u32 }
fn share(f: f32, a: f32, frag: vec4f) -> u32 {
  let n = ign(frag.xy, 0.0); var m = 0u;
  for (var s = 0u; s < 4u; s++) {
    let t = (f32(s) + n) * 0.25; if ((f >= 0.0 && t < f) || (f < 0.0 && t >= -f - 0.001) || (f32((s + 2u) & 3u) + n) * 0.25 >= a) { continue; } m |= 1u << s;
  }
  return m;
}
`, SWAPS: [string, string][] = [
  ['@fragment fn fs(i: VO, @builtin(front_facing) front: bool) -> GOut {', `${SHARING}@fragment fn fs(i: VO, @builtin(front_facing) front: bool) -> Shared {`],
  ['  if (i.tint.a != 0.0 && fadeOut(i.tint.a, i.pos)) { discard; }\n', '  var mask = 15u; if (CUT || i.tint.a != 0.0) { mask = share(i.tint.a, here, i.pos); if (mask == 0u) { discard; } }\n'],
  ['return covered(gOut(', 'let out = gOut('], [', i.pos, i.prev), here);\n', ', i.pos, i.prev); return Shared(vec4f(out.c.rgb, 1.0), mask);\n'],
];

/** Stands in all shaders of the ground: whether shadows come from files (shade.ts). `patch` changes it, and then the ground is asked for its shade where it is drawn and the rings know nothing of light. */
const UNBAKED = 'const BAKED = false;\n';
/** What the painter of the ground writes instead of light (rings.ts): colour and the share of the sun; the way it faces, what it is made of, how much of the sky it sees. Goes in the place of GBUFFER. */
export const PAINTED = `
${MODELS}
@group(0) @binding(7) var zSunvis: texture_2d<f32>;
struct GOut { @location(0) c: vec4f, @location(1) m: vec4f }
var<private> here: vec3f;
${UNBAKED}fn gOut(albedo: vec3f, ao: f32, n: vec3f, rough: f32, mat: vec4f, frag: vec4f, prev: vec4f) -> GOut {
  let uv = here.xz / 4096.0 + 0.5; var land = vec4f(1.0, 0.0, 0.0, 0.0); var sun = 1.0; if (max(abs(here.x), abs(here.z)) < 2046.0) { land = textureSampleLevel(lightTex, sLinear, uv, 0.0); if (!BAKED) { sun = textureSampleLevel(zSunvis, sLinear, uv, 0.0).r; } }
  // the finest ring lies within reach of the shadow map; behind that the blurred shade of the trees has to do
  if (!BAKED && view.more.y > 0.0) { sun *= 1.0 - 0.8 * land.g; } if (mat.z == M_FIELD) { sun *= mix(1.0, ao, 0.35); }
  // one number for two things that never meet: how rough bare ground is, and above a half how much grass stands there. Bare ground lies close below, so that thin grass is not lost when both are averaged
  let stuff = select(0.5 - 0.3 * (1.0 - clamp(rough, 0.0, 1.0)), 0.5 + 0.5 * mat.y, mat.y > 0.02);
  // light that goes to and fro between bright stones, as in shade()
  let l = luma(albedo); let deep = max(ao, ((ao * (2.0404 * l - 0.3324) + (-4.7951 * l + 0.6417)) * ao + (2.7552 * l + 0.6903)) * ao);
  return GOut(vec4f(albedo, sun), vec4f(n.xz * 0.498 + 0.50196, stuff, deep * mix(0.25, 1.0, land.r) * mix(1.0, 0.62, land.g)));
}
`;
/** Light on the ground, which fills most of the picture: as `radiance` for its two kinds, but without what nobody misses there. The light of the air and what the road mirrors of the sky
 *  come from the corners of the mesh, and what is baked comes with the ground. `hard`: road, not land; `sky`: what it mirrors; `trees`: their blurred shade, `held`: how much of it is in `share` (nobody asks for either when all shadows are baked). */
export const GROUND_LIGHT = `${LIT_GROUND}
${UNBAKED}fn groundShade(p: vec3f, v: vec3f, d: f32, n: vec3f, nl: f32) -> f32 { return 1.0; }
// light of the air in this direction, and how much thinner it is at this height
fn airOf(p: vec3f) -> vec4f { return vec4f(z_airLight(normalize(p - frame.cam.xyz)), exp(-max(0.5 * (frame.cam.y + p.y), 0.0) / 1400.0)); }
fn groundLight(p: vec3f, v: vec3f, d: f32, n: vec3f, col: vec3f, share: f32, trees: f32, held: f32, open: f32, rough: f32, grass: f32, hard: f32, sky: vec3f, air: vec4f, frag: vec4f) -> GOut {
  let S = frame.sun.xyz; let nl0 = dot(n, S); let nl = sat(nl0); let nv = clamp(dot(n, v), 0.03, 1.0); let lv = dot(S, v); let a = rough * rough;
  // near by the shadow map tells what keeps the sun away, behind it the blurred shade of the trees, which most rings hold already
  var vis = share; if (BAKED) { vis *= groundShade(p, v, d, n, nl0); } else { vis /= mix(1.0, trees, held); var shadow = trees; let f = smoothstep(frame.splits.y * 0.8, frame.splits.y, d); if (f < 1.0 && vis > 0.01 && nl0 > -0.6) { shadow = mix(z_sunAt(p, n, d), trees, f); } vis *= shadow; }
  // rough ground; and countless upright stems catch a low sun that flat ground would only graze
  let s = lv - nl * nv; let o = mix(0.832, 0.874, hard); var k = 0.0; var sun = col * nl * o * (1.0 + mix(0.7, 0.5, hard) * s / max(select(1.0, max(nl, nv), s > 0.0), 1e-3));
  if (grass > 0.0) {
    k = grass * mix(0.35, 0.8, smoothstep(25.0, 130.0, d)); sun = mix(sun, max(sun, col * 0.52 * sqrt(max(0.0, 1.0 - S.y * S.y)) * (0.72 + 0.28 * lv) * smoothstep(-0.35, 0.12, nl0)), k);
    let through = sq(sq(sat(-lv))) * 0.55 * k; if (through > 0.002) { sun += pow(col, vec3f(0.8, 0.85, 1.0)) * through; }
  }
  let h = normalize(S + v); let shine = z_ggx(sat(dot(n, h)), a) * z_smith(nl, nv, a) * nl; let k5 = pow(1.0 - sat(dot(v, h)), 5.0); let gloss = mix((0.03 + 0.97 * k5) * (1.0 - 0.8 * k), (0.04 + 0.96 * k5) * mix(1.0, select(${EVENING.gloss.toFixed(3)}, 1.0, frame.night.x > 0.5), smoothstep(0.7, 0.95, n.y)), hard);
  let around = z_shIrradiance(n); var c = (sun / PI + vec3f(shine * gloss)) * frame.sunE.rgb * vis + col * open * (around + frame.ground.rgb * mix(0.35, 1.0, vis) * (0.5 - 0.45 * n.y));
  // flat land mirrors a little of the sky behind it, which at such angles is the light of the air; walls and slopes what is around them
  c += mix(mix(around, air.xyz, smoothstep(0.75, 0.97, n.y)) * 0.45, sky, hard) * z_envBrdf(vec3f(0.04), rough, nv).x * open; if (frame.night.y > 0.0) { c += z_lampLight(p, n, v, col, rough, 0.0, k) * max(open, 0.35); }
  let t = exp(-frame.fogBeta.xyz * (d * air.w)); return GOut(vec4f(lenc(c * t + air.xyz * (1.0 - t)) + (ign(frag.xy, 0.0) - 0.5) / 255.0, 1.0));
}
`;

/** What all shaders of the light way have in common: noise comes from a small repeating picture instead of being computed, and no finer levels of pictures, because there is no history that would add them up. */
const calm = (code: string): string => code.replace(/fn vnoise\(p: vec2f\) -> f32 \{[\s\S]*?\n\}\n/, 'fn vnoise(p: vec2f) -> f32 { return textureSampleLevel(blueNoise, sAniso, p / 64.0, 0.0).r; }\n')
  .replace(/fn fbm2\(p: vec2f\)[^\n]*\n/, 'fn fbm2(p: vec2f) -> f32 { return textureSampleLevel(blueNoise, sAniso, p / 64.0, 0.0).g; }\n')
  .replace(/textureSampleBias\((\w+), sAniso, i\.uv, frame\.wind\.w\)/g, 'textureSample($1, sAniso, i.uv)').replaceAll(' + frame.wind.w)', ')').replaceAll(' * exp2(frame.wind.w)', '');
/** Rewrites a shader for the light way. `baked` as in Surface. */
export function patch(code: string, baked = false): string {
  let c = calm(code); if (baked) c = c.replace(UNBAKED, UNBAKED.replace('false', 'true')).replace(/fn groundShade\([^\n]*\n/, () => GROUND_SHADE); if (code.includes(PAINTED)) return c;                                      // the ground is painted with everything the full way knows
  if (c.includes('fn fadeOut(')) for (const [a, b] of SWAPS) { if (!c.includes(a)) throw new Error(`the fading of objects is not where it was: ${a.trim()}`); c = c.replace(a, b); }
  const surface = c.includes(GBUFFER); if (surface) c = c.replace(GBUFFER, LIT_OBJECT);
  if (surface && baked) c = shaded(c);
  if (c.includes(BLENDED)) c = c.replace(BLENDED, (surface ? '' : ENCODE) + LITE_BLENDED);
  return c;
}

/** Smooth noise and the sum of three octaves of it, 64 cells wide, repeating. */
let noise_: Uint8Array | null = null; export const noisePicture = (g: Gpu): GPUTexture => dataTexture(g, 'noise', 512, 512, 'rg8unorm', noisePixels(), 2);
export function noisePixels(): Uint8Array {
  if (noise_) return noise_; const N = 512, C = 64, px = new Uint8Array(N * N * 2), h = (i: number, j: number, m: number, seed: number) => { let x = Math.imul(((i % m) + m) % m + 374761393 * seed, 668265263) ^ Math.imul(((j % m) + m) % m + 1, 2147483647 - 58); x = Math.imul(x ^ (x >>> 13), 1274126177); return ((x ^ (x >>> 16)) >>> 0) / 4294967296; };
  const noise = (x: number, y: number, m: number, seed: number) => { const i = Math.floor(x), j = Math.floor(y), f = x - i, k = y - j, u = f * f * (3 - 2 * f), v = k * k * (3 - 2 * k), a = h(i, j, m, seed), b = h(i + 1, j, m, seed), c = h(i, j + 1, m, seed), d = h(i + 1, j + 1, m, seed); return (a + (b - a) * u) * (1 - v) + (c + (d - c) * u) * v; };
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    const x = (i + 0.5) / N * C, y = (j + 0.5) / N * C, a = noise(x, y, C, 1); px[(j * N + i) * 2] = a * 255 + 0.5; px[(j * N + i) * 2 + 1] = (a * 0.53 + noise(x * 2, y * 2, C * 2, 2) * 0.28 + noise(x * 4, y * 4, C * 4, 3) * 0.19) * 255 + 0.5;
  }
  return noise_ = px;
}
