/** The light way of drawing a frame, for tablets and weak graphics chips: one picture in which every surface arrives already lit,
 *  smoothed by the hardware, a little glow from three tiny pictures, and one last pass that brings it up to the size of the screen. No history, no blur, no shafts. */
import { type Gpu, T, screenPass, target } from './gpu.ts';
import { FRAME, MATHS, POSITION, SKY } from './wgsl/common.ts';
import { DEPTH } from './wgsl/gbuffer.ts';
import { EVENING } from './evening.ts';
import { HEAVEN } from './wgsl/light.ts';
import { FINAL } from './wgsl/post.ts';
import { LITE_FORMAT, SAMPLES } from './surface.ts';

const DECODE = `fn dec(e: vec3f) -> vec3f { let y = min(e * e, vec3f(0.985)); return y / (1.0 - y) / frame.lens.w; }`;
const SKY_BEHIND = /* wgsl */`${FRAME}${MATHS}
@group(1) @binding(0) var skyLut: texture_2d<f32>;
@group(1) @binding(1) var cloudTex: texture_2d<f32>;
${POSITION}${SKY}${HEAVEN}
@fragment fn fs(i: FS) -> @location(0) vec4f {
  let dir = viewRay(i.uv); var k = vec3f(0.0); if (dir.y > -0.01) { let c = textureSampleLevel(cloudTex, sLinear, cloudUv(dir), 0.0); let n = vnoise(vec2f(atan2(dir.x, -dir.z), asin(dir.y) * 2.3) * 46.0) * 0.5; k = vec3f(c.rg / max(c.b, 0.35), smoothstep(0.0, 1.0, (c.b - n) / (1.0 - n) * 1.15)); }
  let c = clouds(dir, skyRadiance(dir) + (sunDisc(dir) + stars(dir)) * (1.0 - 0.9 * k.b), k) * frame.lens.w; return vec4f(sqrt(c / (1.0 + c)) + (ign(i.pos.xy, 0.0) - 0.5) / 255.0, 1.0);
}`;
/** The picture may fill only the first corner of its texture (`Lite.part`): a place in it, from 0 to 1, as one in the texture. */
const PART = /* wgsl */`fn inPart(uv: vec2f) -> vec2f { return clamp(uv * frame.res.xy, vec2f(0.5), frame.res.xy - 0.5) / vec2f(textureDimensions(src)); }`;
const SHRINK = (first: boolean) => /* wgsl */`${FRAME}
@group(1) @binding(0) var src: texture_2d<f32>;
${DECODE}
${first ? PART : ''}
fn tap(uv: vec2f) -> vec3f { ${first ? 'return dec(textureSampleLevel(src, sLinear, inPart(uv), 0.0).rgb);' : 'return textureSampleLevel(src, sLinear, uv, 0.0).rgb;'} }
@fragment fn fs(i: FS) -> @location(0) vec4f {
  ${first ? 'let e = frame.res.zw; return vec4f((tap(i.uv + vec2f(-e.x, -e.y)) + tap(i.uv + vec2f(e.x, -e.y)) + tap(i.uv + vec2f(-e.x, e.y)) + tap(i.uv + e)) * 0.25, 1.0);'
    // every point of the larger picture counts the same, or the shine of a small lamp comes and goes while it moves. These two are tiny, sixteen looks cost next to nothing
    : 'let s = fwidth(i.uv) * 0.25; var c = vec3f(0.0); for (var y = 0; y < 4; y++) { for (var x = 0; x < 4; x++) { c += tap(i.uv + (vec2f(f32(x), f32(y)) - 1.5) * s); } } return vec4f(c / 16.0, 1.0);'}
}`;

/** Reads a tiny picture as smooth hills (cubic B-splines, four taps). Read in a straight way its few points are squares, and a lamp close by had a square halo as wide as a tenth of the screen. */
const SOFT = (t: string) => /* wgsl */`fn soft_${t}(uv: vec2f) -> vec3f {
  let s = vec2f(textureDimensions(${t})); let p = uv * s - 0.5; let f = fract(p); let i = p - f; let f2 = f * f; let f3 = f2 * f;
  let b = (4.0 - 6.0 * f2 + 3.0 * f3) / 6.0; let d = f3 / 6.0; let k = (1.0 + 3.0 * f + 3.0 * f2 - 3.0 * f3) / 6.0 + d; let u = (i - 0.5 + b / (1.0 - k)) / s; let v = (i + 1.5 + d / k) / s;
  return mix(mix(textureSampleLevel(${t}, sLinear, u, 0.0).rgb, textureSampleLevel(${t}, sLinear, vec2f(v.x, u.y), 0.0).rgb, k.x), mix(textureSampleLevel(${t}, sLinear, vec2f(u.x, v.y), 0.0).rgb, textureSampleLevel(${t}, sLinear, v, 0.0).rgb, k.x), k.y);
}
`;

/** What of the interface lies over the whole picture: the dark edges on which the numbers of a ride stand, and the red one after a hit (ui/edges.ts, `.hurt` in ui.css). Here they cost a few sums a pixel, as layers of the page a second and third blending of the whole screen. */
const EDGES = { room: 'struct Last { x: f32, y: f32, z: f32, w: f32, edge: vec4f, start: vec4f, steep: vec4f, more: vec4f }\n', lay: /* wgsl */`
  s = mix(s, vec3f(22.0, 13.0, 7.0) / 255.0, o.edge.z * (o.edge.x + dot(o.more, saturate((vec4f(uv.y) - o.start) * o.steep))));
  if (o.edge.y > 0.0) { let t = length((uv - vec2f(0.5, 0.48)) / vec2f(0.76, 0.78)); s = mix(s, vec3f(190.0, 15.0, 7.0) / 255.0, o.edge.y * (0.34 * sat((t - 0.58) / 0.20) + 0.48 * sat((t - 0.78) / 0.22))); }
` };

/** All three glows in one, so that the last pass, which has many more pixels, reads it once instead of nine times. */
const GLOW = /* wgsl */`${FRAME}
@group(1) @binding(0) var glowA: texture_2d<f32>;
@group(1) @binding(1) var glowB: texture_2d<f32>;
@group(1) @binding(2) var glowC: texture_2d<f32>;
${SOFT('glowB')}${SOFT('glowC')}
@fragment fn fs(i: FS) -> @location(0) vec4f { return vec4f(textureSampleLevel(glowA, sLinear, i.uv, 0.0).rgb * 1.1 + soft_glowB(i.uv) * 1.6 + soft_glowC(i.uv) * 1.4, 1.0); }`;

/** Between two marks of the last pass of the full way. */
const piece = (from: string, to: string): string => { const a = FINAL.indexOf(from), b = FINAL.indexOf(to, a); if (a < 0 || b < 0) throw new Error(`the last pass has changed, see lite.ts: ${from.trim()}`); return FINAL.slice(a, b); };
const FILM = '// toe, straight middle', FS = '@fragment fn fs(i: V)', GRADE = '  // grade: ', GRAIN = '  let bn = ', TONES = 64, SLICES = 8;
/** What the grade of the full way makes of every colour, looked up instead of worked out for every pixel of the screen: `TONES` steps of red, green and blue each, the slices for blue in rows of `SLICES`.
 *  With half as many steps strong colours of leaves were off by five of 255, with these by less than two. */
const TABLE = /* wgsl */`${FRAME}${MATHS}
${piece(FILM, 'fn flare(')}
@fragment fn fs(i: FS) -> @location(0) vec4f {
  let p = vec2u(i.pos.xy); let e = vec3f(f32(p.x % ${TONES}u), f32(p.y % ${TONES}u), f32(p.x / ${TONES}u + p.y / ${TONES}u * ${SLICES}u)) / ${TONES - 1}.0; let y = min(e * e, vec3f(0.996)); var c = y / (1.0 - y);
${piece(GRADE, GRAIN).replace(' * o.x;', ';')}  return vec4f(s, 1.0);
}`;

/** How the picture looks between the pixels that were drawn. After the edge-adaptive upsampling that AMD has published as the first half of FSR 1, written anew: twelve neighbours are weighed by a hill that is
 *  turned and stretched along the edge between them, so that slanted lines get no steps. Three things differ, for phones:
 *  - where the four nearest hardly differ their plain mean is enough. That is true for seven of ten pixels;
 *  - what the hill adds to the plain mean is made stronger, but stays near the colours of the four nearest. That stands in for the second half, a pass that sharpens;
 *  - it works on the colours as the light way keeps them, which are spread evenly for the eye. */
const KEEN = /* wgsl */`
fn drawn(p: vec2i) -> vec3f { return textureLoad(src, clamp(p, vec2i(0), vec2i(frame.res.xy) - 1), 0).rgb; }
fn grey(c: vec3f) -> f32 { return dot(c, vec3f(0.5, 1.0, 0.5)); }
fn hill(x: vec4f, y: vec4f, dir: vec2f, wide: vec2f, lobe: f32) -> vec4f {
  let u = (x * dir.x + y * dir.y) * wide.x; let v = (y * dir.x - x * dir.y) * wide.y; let d = min(u * u + v * v, vec4f(1.0 / lobe)); let a = 0.4 * d - 1.0; let b = lobe * d - 1.0; return (1.5625 * a * a - 0.5625) * b * b;
}
fn keen(uv: vec2f) -> vec3f {
  let at = uv * frame.res.xy - 0.5; let i = vec2i(floor(at)); let f = at - floor(at); let f4 = drawn(i); let g4 = drawn(i + vec2i(1, 0)); let j4 = drawn(i + vec2i(0, 1)); let k4 = drawn(i + vec2i(1, 1)); let plain = mix(mix(f4, g4, f.x), mix(j4, k4, f.x), f.y);
  let F = grey(f4); let G = grey(g4); let J = grey(j4); let K = grey(k4); let differ = max(max(F, G), max(J, K)) - min(min(F, G), min(J, K)); if (differ < 0.05) { return plain; }
  //   b c          the four in the middle are the nearest ones
  // e f g h
  // i j k l
  //   n o
  let b4 = drawn(i + vec2i(0, -1)); let c4 = drawn(i + vec2i(1, -1)); let e4 = drawn(i + vec2i(-1, 0)); let h4 = drawn(i + vec2i(2, 0)); let i4 = drawn(i + vec2i(-1, 1)); let l4 = drawn(i + vec2i(2, 1)); let n4 = drawn(i + vec2i(0, 2)); let o4 = drawn(i + vec2i(1, 2));
  let B = grey(b4); let C = grey(c4); let E = grey(e4); let H = grey(h4); let I = grey(i4); let L = grey(l4); let N = grey(n4); let O = grey(o4);
  // which way it gets brighter around each of the four, and how steadily: an edge does, a thin line or noise goes up and down
  let share = vec4f((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y); let dx = vec4f(G - E, H - F, K - I, L - J); let dy = vec4f(J - B, K - C, N - F, O - G);
  let sx = min(abs(dx) / max(max(abs(vec4f(G - F, H - G, K - J, L - K)), abs(vec4f(F - E, G - F, J - I, K - J))), vec4f(1e-4)), vec4f(1.0)); let sy = min(abs(dy) / max(max(abs(vec4f(J - F, K - G, N - J, O - K)), abs(vec4f(F - B, G - C, J - F, K - G))), vec4f(1e-4)), vec4f(1.0));
  var edge = dot(sx * sx + sy * sy, share) * 0.5; edge *= edge; let rise = vec2f(dot(dx, share), dot(dy, share)); let r = dot(rise, rise); var dir = vec2f(1.0, 0.0); if (r > 3e-5) { dir = rise / sqrt(r); }
  let wide = vec2f(1.0 + (1.0 / max(abs(dir.x), abs(dir.y)) - 1.0) * edge, 1.0 - 0.5 * edge); let lobe = 0.5 - 0.29 * edge;
  let p = hill(vec4f(0.0, 1.0, 0.0, 1.0) - f.x, vec4f(0.0, 0.0, 1.0, 1.0) - f.y, dir, wide, lobe); let q = hill(vec4f(0.0, 1.0, -1.0, 2.0) - f.x, vec4f(-1.0, -1.0, 0.0, 0.0) - f.y, dir, wide, lobe); let t = hill(vec4f(-1.0, 2.0, 0.0, 1.0) - f.x, vec4f(1.0, 1.0, 2.0, 2.0) - f.y, dir, wide, lobe);
  let c = (f4 * p.x + g4 * p.y + j4 * p.z + k4 * p.w + b4 * q.x + c4 * q.y + e4 * q.z + h4 * q.w + i4 * t.x + l4 * t.y + n4 * t.z + o4 * t.w) / dot(p + q + t, vec4f(1.0));
  let lo = min(min(f4, g4), min(j4, k4)); let hi = max(max(f4, g4), max(j4, k4)); let room = (hi - lo) * 0.15; return clamp(plain + (c - plain) * 2.2 * smoothstep(0.05, 0.12, differ), lo - room, hi + room);
}`;

/** The last pass of the full way with another beginning: colours come encoded and have to be brought up to the size of the screen, and at speed the edges of the picture rush past.
 *  There is no depth to ask here: where the picture is as bright as the sun's disc, the sun is in view. */
const LAST = /* wgsl */`${FRAME}${MATHS}
@group(1) @binding(0) var src: texture_2d<f32>;
@group(1) @binding(1) var glow: texture_2d<f32>;
@group(1) @binding(2) var tones: texture_2d<f32>;
@group(1) @binding(3) var<uniform> o: vec4f;                 // fade to black, grain, rush, vignette
${PART}
fn seen(g: f32) -> f32 { let e = frame.sunE.g * ${EVENING.disc.toFixed(1)} * frame.lens.w; let full = select(sqrt(e / (1.0 + e)), 1.0, frame.night.x > 0.5); return smoothstep(full * 0.93, full * 0.98, g); }
// the light way keeps smooth noise where the full one has blue noise, so the grain comes from a few shuffled bits
fn grain(p: vec2u, t: u32) -> vec2f { var h = p.x * 1664525u + p.y * 22695477u + t * 1013904223u; h = (h ^ (h >> 16u)) * 0x45d9f3bu; h = (h ^ (h >> 16u)) * 0x45d9f3bu; h = h ^ (h >> 16u); return vec2f(f32(h & 0xffffu), f32(h >> 16u)) / 65535.0; }
${piece('struct V {', FILM).replace('select(0.0, 1.0 / 24.0, textureLoad(gDepth, vec2i(q * frame.res.xy), 0) == 0.0)', 'seen(textureLoad(src, vec2i(q * frame.res.xy), 0).g) / 24.0')}${piece('fn flare(', FS)}${KEEN}
fn light(e: vec3f) -> vec3f { let y = min(e * e, vec3f(0.985)); return y / (1.0 - y); }
fn look(uv: vec2f) -> vec3f { return light(textureSampleLevel(src, sLinear, inPart(uv), 0.0).rgb); }
fn slice(p: vec2f, z: f32) -> vec3f { let y = floor(z / ${SLICES}.0); return textureSampleLevel(tones, sLinear, (p + 0.5 + vec2f(z - y * ${SLICES}.0, y) * ${TONES}.0) / ${TONES * SLICES}.0, 0.0).rgb; }
fn toned(e: vec3f) -> vec3f { let p = e * ${TONES - 1}.0; let z = min(floor(p.z), ${TONES - 2}.0); return mix(slice(p.xy, z), slice(p.xy, z + 1.0), p.z - z); }
${FS} -> @location(0) vec4f {
  let uv = i.uv; let q = uv - 0.5; let rush = q * smoothstep(0.26, 0.72, length(q * vec2f(1.0, 1.35))) * o.z * 0.011; var c: vec3f;
  // what rushes past by more than a pixel is smeared anyway
  if (length(rush) * frame.res.x > 0.15) { c = look(uv); let j = ign(i.pos.xy, 0.0); for (var k = 1; k < 6; k++) { c += look(uv - rush * (f32(k) - j)); } c /= 6.0; }
  else if (all(frame.res.xy == frame.outRes.xy)) { c = light(drawn(vec2i(i.pos.xy))); } else { c = light(keen(uv)); }
  let bl = textureSampleLevel(glow, sLinear, uv, 0.0).rgb; c = c * 0.958 + (bl * vec3f(0.05268, 0.04658, 0.0424) + flare(uv, i.sun)) * frame.lens.w;
  c *= 1.0 - o.w * smoothstep(0.25, 1.05, length(q * vec2f(1.18, 1.0)) * 1.35); var s = toned(sqrt(c / (1.0 + c))); s = max((s + 0.055) * o.x - 0.055, vec3f(0.0));
${piece(GRAIN, '\n  return vec4f(s, 1.0);').replace(/textureLoad\(blueNoise, [^;]*?\)\.rg - 0\.5;/, 'grain(vec2u(i.pos.xy), u32(frame.lens.z)) - 0.5;')}
  return vec4f(s, 1.0);
}`;
if (!LAST.includes('seen(textureLoad') || !LAST.includes('= grain(') || TABLE.includes('o.x')) throw new Error('the last pass has changed, see lite.ts');

export interface Lite {
  /** Makes the pictures, as large as they can be needed. */ allocate(w: number, h: number): void;
  /** How much of them is drawn from now on, from the first corner. Nothing is made anew for that, so it costs nothing and may change from picture to picture. */ part(w: number, h: number): void;
  readonly width: number; readonly height: number;
  /** The picture and its glow. `draw` puts surfaces and what is blended over them into the open pass. */
  encode(enc: GPUCommandEncoder, frameGroup: GPUBindGroup, night: boolean, draw: { solid(p: GPURenderPassEncoder): void; over(p: GPURenderPassEncoder): void }): void;
  /** The last pass; `file` for pictures that are read back. */
  show(enc: GPUCommandEncoder, out: GPUTextureView, frameGroup: GPUBindGroup, file: boolean, end?: GPURenderPassTimestampWrites): void;
  /** Smallest glow picture: what the eye adapts to. */
  readonly meter: GPUTexture;
}

export function createLite(g: Gpu, frameLayout: GPUBindGroupLayout, tex: { skyLut(): GPUTexture; clouds: GPUTexture }, options: GPUBuffer): Lite {
  const sky = screenPass(g, 'sky', SKY_BEHIND, [LITE_FORMAT], ['tex', 'tex'], [frameLayout], { multisample: { count: SAMPLES }, depthStencil: { format: DEPTH, depthCompare: 'greater-equal', depthWriteEnabled: false } });
  const first = screenPass(g, 'glow first', SHRINK(true), [g.hdr], ['tex'], [frameLayout]), next = screenPass(g, 'glow next', SHRINK(false), [g.hdr], ['tex'], [frameLayout]), sum = screenPass(g, 'glow sum', GLOW, [g.hdr], ['tex', 'tex', 'tex'], [frameLayout]), table = screenPass(g, 'glow tones', TABLE, ['rgba8unorm'], [], [frameLayout]), slots = ['tex', 'tex', 'tex', 'uniform'] as const;
  const last = screenPass(g, 'to the screen', LAST, [g.format], [...slots], [frameLayout], { vertexEntry: 'vsFinal' }), stillPass = screenPass(g, 'to a file', LAST, ['rgba8unorm'], [...slots], [frameLayout], { vertexEntry: 'vsFinal' });
  const tones = target(g, 'tones', TONES * SLICES, TONES * SLICES, 'rgba8unorm'); let light: boolean | null = null, width = 0, height = 0, pw = 0, ph = 0;
  let many: GPUTexture | null = null, deep: GPUTexture | null = null, one: GPUTexture | null = null, glow: GPUTexture[] = [], gs: Record<'sky' | 'first' | 'b' | 'c' | 'sum' | 'last' | 'still', GPUBindGroup>;
  const small = (enc: GPUCommandEncoder, label: string, view: GPUTextureView, pass: typeof first, frameGroup: GPUBindGroup, b?: GPUBindGroup, timestampWrites?: GPURenderPassTimestampWrites) => { const q = enc.beginRenderPass({ label, colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }], timestampWrites }); pass.draw(q, ...(b ? [frameGroup, b] : [frameGroup])); q.end(); };
  return {
    get meter() { return glow[2]; }, get width() { return width; }, get height() { return height; }, part(w, h) { pw = Math.min(w, width); ph = Math.min(h, height); },
    allocate(w, h) {
      if (width === w && height === h) return; width = pw = w; height = ph = h; for (const t of [many, deep, one, ...glow]) t?.destroy(); const S = T.sampled | T.target, multi = (label: string, format: GPUTextureFormat) => g.device.createTexture({ label, size: [w, h], format, sampleCount: SAMPLES, usage: T.target });
      many = multi('samples', LITE_FORMAT); deep = multi('depth', DEPTH); one = target(g, 'picture', w, h, LITE_FORMAT, S); glow = [2, 4, 6, 2].map((k, i) => target(g, `glow ${i}`, Math.max(1, w >> k), Math.max(1, h >> k), g.hdr, S | T.copySrc));
      const end = [one, glow[3], tones, options]; gs = { sky: sky.bind([tex.skyLut(), tex.clouds]), first: first.bind([one]), b: next.bind([glow[0]]), c: next.bind([glow[1]]), sum: sum.bind(glow.slice(0, 3)), last: last.bind(end), still: stillPass.bind(end) };
    },
    encode(enc, frameGroup, night, draw) {
      if (light !== night) { light = night; small(enc, 'glow tones', tones.createView(), table, frameGroup); }
      // `part` is for gl/device.ts, which clears and copies no more than that; WebGPU does not know the word and has to clear all of it, but draws no more either
      const some = pw < width || ph < height, p = enc.beginRenderPass({ label: 'picture', ...(some ? { part: [pw, ph] } : {}), colorAttachments: [{ view: many!.createView(), resolveTarget: one!.createView(), loadOp: 'clear', storeOp: 'discard', clearValue: [0, 0, 0, 1] }], depthStencilAttachment: { view: deep!.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'discard' } });
      if (some) { p.setViewport(0, 0, pw, ph, 0, 1); p.setScissorRect(0, 0, pw, ph); }
      draw.solid(p); sky.draw(p, frameGroup, gs.sky); draw.over(p); p.end();
      small(enc, 'glow first', glow[0].createView(), first, frameGroup, gs.first); small(enc, 'glow next', glow[1].createView(), next, frameGroup, gs.b); small(enc, 'glow last', glow[2].createView(), next, frameGroup, gs.c); small(enc, 'glow sum', glow[3].createView(), sum, frameGroup, gs.sum);
    },
    show(enc, out, frameGroup, file, end) { small(enc, 'to the screen', out, file ? stillPass : last, frameGroup, file ? gs.still : gs.last, end); },
  };
}
