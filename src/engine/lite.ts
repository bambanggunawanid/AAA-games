/** The light way of drawing a frame, for tablets and weak graphics chips: one picture in which every surface arrives already lit,
 *  smoothed by the hardware, a little glow from three tiny pictures, and one last pass to the screen. No history, no blur, no shafts. */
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
const SHRINK = (first: boolean) => /* wgsl */`${FRAME}
@group(1) @binding(0) var src: texture_2d<f32>;
${DECODE}
fn tap(uv: vec2f) -> vec3f { let c = textureSampleLevel(src, sLinear, uv, 0.0).rgb; ${first ? 'return dec(c);' : 'return c;'} }
@fragment fn fs(i: FS) -> @location(0) vec4f {
  ${first ? 'let e = 1.0 / vec2f(textureDimensions(src)); return vec4f((tap(i.uv + vec2f(-e.x, -e.y)) + tap(i.uv + vec2f(e.x, -e.y)) + tap(i.uv + vec2f(-e.x, e.y)) + tap(i.uv + e)) * 0.25, 1.0);'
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

/** The last pass of the full way with another beginning: colour comes encoded, glow in three pieces, and at speed the edges of the picture rush past. */
function finalCode(): string {
  let c = FINAL.replace('@group(1) @binding(1) var bloomTex: texture_2d<f32>;\n@group(1) @binding(2) var gDepth: texture_depth_2d;\n@group(1) @binding(3) var<uniform> o: vec4f;',
    '@group(1) @binding(1) var glowA: texture_2d<f32>;\n@group(1) @binding(2) var glowB: texture_2d<f32>;\n@group(1) @binding(3) var glowC: texture_2d<f32>;\n@group(1) @binding(4) var<uniform> o: vec4f;');
  // there is no depth to ask here: where the picture is as bright as the sun's disc, the sun is in view
  c = c.replace('struct V {', `${DECODE}\n${SOFT('glowB')}${SOFT('glowC')}fn seen(g: f32) -> f32 { let e = frame.sunE.g * ${EVENING.disc.toFixed(1)} * frame.lens.w; let full = select(sqrt(e / (1.0 + e)), 1.0, frame.night.x > 0.5); return smoothstep(full * 0.93, full * 0.98, g); }\nstruct V {`).replace('select(0.0, 1.0 / 24.0, textureLoad(gDepth, vec2i(q * frame.res.xy), 0) == 0.0)', 'seen(textureLoad(src, vec2i(q * frame.res.xy), 0).g) / 24.0');
  // the light way keeps smooth noise where the full one has blue noise, so the grain comes from a few shuffled bits
  const g = /textureLoad\(blueNoise, [^;]*?\)\.rg - 0\.5;/; if (!g.test(c)) throw new Error('the grain has changed, see lite.ts');
  c = c.replace(g, 'grain(vec2u(i.pos.xy), u32(frame.lens.z)) - 0.5;').replace('struct V {', `fn grain(p: vec2u, t: u32) -> vec2f { var h = p.x * 1664525u + p.y * 22695477u + t * 1013904223u; h = (h ^ (h >> 16u)) * 0x45d9f3bu; h = (h ^ (h >> 16u)) * 0x45d9f3bu; h = h ^ (h >> 16u); return vec2f(f32(h & 0xffffu), f32(h >> 16u)) / 65535.0; }\nstruct V {`);
  const end = '  return vec4f(s, 1.0);\n}'; if (!c.endsWith(end)) throw new Error('the end of the last pass has changed, see lite.ts');
  c = c.replace('var<uniform> o: vec4f;', 'var<uniform> o: Last;').replace('struct V {', `${EDGES.room}struct V {`).slice(0, -end.length) + EDGES.lay + end;
  const a = c.indexOf('  var c = textureSampleLevel(src, sLinear, uv, 0.0).rgb;'), b = c.indexOf('  let bl = textureSampleLevel(bloomTex'), e = c.indexOf('\n', b);
  if (a < 0 || b < 0) throw new Error('the last pass has changed, see lite.ts');
  return `${c.slice(0, a)}  var c = dec(textureSampleLevel(src, sLinear, uv, 0.0).rgb); let rush = smoothstep(0.10, 0.60, length(q * vec2f(1.0, 1.35))) * o.z;
  if (rush > 0.002) { let j = ign(i.pos.xy, 0.0); for (var k = 1; k < 6; k++) { c += dec(textureSampleLevel(src, sLinear, uv - q * rush * (f32(k) - j) * 0.016, 0.0).rgb); } c /= 6.0; }
  let bl = textureSampleLevel(glowA, sLinear, uv, 0.0).rgb * 1.1 + soft_glowB(uv) * 1.6 + soft_glowC(uv) * 1.4; c = mix(c, bl * vec3f(1.04, 0.99, 0.95), 0.042) + bl * vec3f(0.009, 0.005, 0.0025) + flare(uv, i.sun);${c.slice(e)}`;
}

export interface Lite {
  allocate(W: number, H: number, w: number, h: number): void;
  /** The picture and its glow. `draw` puts surfaces and what is blended over them into the open pass. */
  encode(enc: GPUCommandEncoder, frameGroup: GPUBindGroup, draw: { solid(p: GPURenderPassEncoder): void; over(p: GPURenderPassEncoder): void }): void;
  /** The last pass; `file` for pictures that are read back. */
  show(enc: GPUCommandEncoder, out: GPUTextureView, frameGroup: GPUBindGroup, file: boolean, end?: GPURenderPassTimestampWrites): void;
  /** Smallest glow picture: what the eye adapts to. */
  readonly meter: GPUTexture;
}

export function createLite(g: Gpu, frameLayout: GPUBindGroupLayout, tex: { skyLut(): GPUTexture; clouds: GPUTexture }, options: GPUBuffer): Lite {
  const sky = screenPass(g, 'sky', SKY_BEHIND, [LITE_FORMAT], ['tex', 'tex'], [frameLayout], { multisample: { count: SAMPLES }, depthStencil: { format: DEPTH, depthCompare: 'greater-equal', depthWriteEnabled: false } });
  const first = screenPass(g, 'glow first', SHRINK(true), [g.hdr], ['tex'], [frameLayout]), next = screenPass(g, 'glow next', SHRINK(false), [g.hdr], ['tex'], [frameLayout]), slots = ['tex', 'tex', 'tex', 'tex', 'uniform'] as const, code = finalCode();
  const last = screenPass(g, 'to the screen', code, [g.format], [...slots], [frameLayout], { vertexEntry: 'vsFinal' }), stillPass = screenPass(g, 'to a file', code, ['rgba8unorm'], [...slots], [frameLayout], { vertexEntry: 'vsFinal' });
  let many: GPUTexture | null = null, deep: GPUTexture | null = null, one: GPUTexture | null = null, glow: GPUTexture[] = [], gs: Record<'sky' | 'first' | 'b' | 'c' | 'last' | 'still', GPUBindGroup>, size = '';
  const small = (enc: GPUCommandEncoder, label: string, view: GPUTextureView, pass: typeof first, frameGroup: GPUBindGroup, b: GPUBindGroup, timestampWrites?: GPURenderPassTimestampWrites) => { const q = enc.beginRenderPass({ label, colorAttachments: [{ view, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }], timestampWrites }); pass.draw(q, frameGroup, b); q.end(); };
  return {
    get meter() { return glow[2]; },
    allocate(_W, _H, w, h) {
      if (size !== `${w}x${h}`) {
        size = `${w}x${h}`; for (const t of [many, deep, one, ...glow]) t?.destroy(); const S = T.sampled | T.target, multi = (label: string, format: GPUTextureFormat) => g.device.createTexture({ label, size: [w, h], format, sampleCount: SAMPLES, usage: T.target });
        many = multi('samples', LITE_FORMAT); deep = multi('depth', DEPTH); one = target(g, 'picture', w, h, LITE_FORMAT, S);
        glow = [2, 4, 6].map((k, i) => target(g, `glow ${i}`, Math.max(1, w >> k), Math.max(1, h >> k), g.hdr, S | T.copySrc));
      }
      const end = [one!, ...glow, options]; gs = { sky: sky.bind([tex.skyLut(), tex.clouds]), first: first.bind([one!]), b: next.bind([glow[0]]), c: next.bind([glow[1]]), last: last.bind(end), still: stillPass.bind(end) };
    },
    encode(enc, frameGroup, draw) {
      const p = enc.beginRenderPass({ label: 'picture', colorAttachments: [{ view: many!.createView(), resolveTarget: one!.createView(), loadOp: 'clear', storeOp: 'discard', clearValue: [0, 0, 0, 1] }], depthStencilAttachment: { view: deep!.createView(), depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'discard' } });
      draw.solid(p); sky.draw(p, frameGroup, gs.sky); draw.over(p); p.end();
      small(enc, 'glow first', glow[0].createView(), first, frameGroup, gs.first); small(enc, 'glow next', glow[1].createView(), next, frameGroup, gs.b); small(enc, 'glow last', glow[2].createView(), next, frameGroup, gs.c);
    },
    show(enc, out, frameGroup, file, end) { small(enc, 'to the screen', out, file ? stillPass : last, frameGroup, file ? gs.still : gs.last, end);
    },
  };
}
