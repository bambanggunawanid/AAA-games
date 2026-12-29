/** Texture upload: decode, linear-light mips, and block compression on the GPU to keep video memory and its traffic in check:
 *  BC7 mode 6 and BC5 on desktops, ASTC 4x4 and EAC RG11 on tablets and phones. */
import { type Gpu, T, U, buffer, computePass, generateMips, mipCount, dataTexture, type ComputePass } from './gpu.ts';
import { lift, liftLater } from './gl/pack.ts';
import { type Place, shelvesOf } from './gl/shelf.ts';
import type { Chores } from './chores.ts';

export type TexKind = 'color' | 'color-cut' | 'normal' | 'data';

const LOAD = /* wgsl */`
struct P { w: u32, h: u32, stride: u32, at: u32 }
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> p: P;
var<private> px: array<vec4f, 16>;
fn load(b: vec2u) { for (var i = 0u; i < 16u; i++) { let c = min(b * 4u + vec2u(i & 3u, i >> 2u), vec2u(p.w, p.h) - 1u); px[i] = textureLoad(src, vec2i(c), 0) * 255.0; } }
var<private> bits: array<u32, 4>; var<private> pos: u32;
fn put(v: u32, n: u32) { let i = pos >> 5u; let s = pos & 31u; bits[i] |= v << s; if (s + n > 32u) { bits[i + 1u] |= v >> (32u - s); } pos += n; }
// The line through the block's colours that fits best, and its two ends after one least-squares pass with n steps between them.
struct Line { a: vec4f, b: vec4f }
fn fit(n: f32) -> Line {
  var mean = vec4f(0.0); for (var i = 0u; i < 16u; i++) { mean += px[i]; } mean /= 16.0;
  var m = mat4x4f(); for (var i = 0u; i < 16u; i++) { let d = px[i] - mean; m[0] += d * d.x; m[1] += d * d.y; m[2] += d * d.z; m[3] += d * d.w; }
  var axis = vec4f(1.0, 1.1, 0.9, 0.3);
  for (var k = 0u; k < 6u; k++) { let v = m * axis; let l = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))); if (l < 1e-6) { break; } axis = v / l; }
  axis = normalize(axis);
  var lo = 1e9; var hi = -1e9; for (var i = 0u; i < 16u; i++) { let t = dot(px[i] - mean, axis); lo = min(lo, t); hi = max(hi, t); }
  var a = clamp(mean + axis * lo, vec4f(0.0), vec4f(255.0)); var b = clamp(mean + axis * hi, vec4f(0.0), vec4f(255.0));
  var aa = 0.0; var ab = 0.0; var bb = 0.0; var ax = vec4f(0.0); var bx = vec4f(0.0); let d = b - a; let dd = dot(d, d);
  if (dd > 1.0) {
    for (var i = 0u; i < 16u; i++) { let t = round(clamp(dot(px[i] - a, d) / dd, 0.0, 1.0) * n) / n; let u = 1.0 - t; aa += u * u; ab += u * t; bb += t * t; ax += px[i] * u; bx += px[i] * t; }
    let det = aa * bb - ab * ab;
    if (det > 1e-4) { a = clamp((ax * bb - bx * ab) / det, vec4f(0.0), vec4f(255.0)); b = clamp((bx * aa - ax * ab) / det, vec4f(0.0), vec4f(255.0)); }
  }
  return Line(a, b);
}`;

export const BC = /* wgsl */`${LOAD}
// BC4: one channel, eight levels between the extremes
fn bc4(ch: u32) -> vec2u {
  var lo = 255.0; var hi = 0.0;
  for (var i = 0u; i < 16u; i++) { let v = px[i][ch]; lo = min(lo, v); hi = max(hi, v); }
  let a = u32(hi + 0.5); let b = u32(lo + 0.5);
  var r = vec2u(a | (b << 8u), 0u);
  if (a == b) { return r; }
  for (var i = 0u; i < 16u; i++) {
    let t = u32(clamp((f32(a) - px[i][ch]) / f32(a - b) * 7.0 + 0.5, 0.0, 7.0));
    let k = select(select(t + 1u, 1u, t == 7u), 0u, t == 0u);
    let bit = 16u + i * 3u;
    if (bit < 32u) { r.x |= k << bit; if (bit > 29u) { r.y |= k >> (32u - bit); } } else { r.y |= k << (bit - 32u); }
  }
  return r;
}
@compute @workgroup_size(8, 8) fn bc5(@builtin(global_invocation_id) id: vec3u) {
  let n = vec2u((p.w + 3u) / 4u, (p.h + 3u) / 4u); if (any(id.xy >= n)) { return; }
  load(id.xy); let o = p.at + id.y * p.stride + id.x * 4u; let r = bc4(0u); let g = bc4(1u);
  dst[o] = r.x; dst[o + 1u] = r.y; dst[o + 2u] = g.x; dst[o + 3u] = g.y;
}

// BC7 mode 6: one line through RGBA, 7 bit ends with a shared low bit each, 16 steps
const W = array<f32, 16>(0.0, 4.0, 9.0, 13.0, 17.0, 21.0, 26.0, 30.0, 34.0, 38.0, 43.0, 47.0, 51.0, 55.0, 60.0, 64.0);
struct End { c: vec4u, p: u32 }
fn quant(v: vec4f) -> End {   // best of the two low bits
  let q0 = clamp(floor(v * 0.5 + 0.5), vec4f(0.0), vec4f(127.0)); let q1 = clamp(floor((v - 1.0) * 0.5 + 0.5), vec4f(0.0), vec4f(127.0));
  let e0 = v - q0 * 2.0; let e1 = v - q1 * 2.0 - 1.0;
  if (v.a > 254.5) { return End(vec4u(vec4f(q1.xyz, 127.0)), 1u); }
  if (dot(e0, e0) <= dot(e1, e1)) { return End(vec4u(q0), 0u); } return End(vec4u(q1), 1u);
}
@compute @workgroup_size(8, 8) fn bc7(@builtin(global_invocation_id) id: vec3u) {
  let n = vec2u((p.w + 3u) / 4u, (p.h + 3u) / 4u); if (any(id.xy >= n)) { return; }
  load(id.xy);
  let l = fit(15.0); let a = l.a; let b = l.b;
  var e0 = quant(a); var e1 = quant(b);
  let fa = vec4f(e0.c * 2u + e0.p); let fb = vec4f(e1.c * 2u + e1.p); let d = fb - fa; let dd = max(dot(d, d), 1e-6);
  var ix: array<u32, 16>;
  for (var i = 0u; i < 16u; i++) {
    let t = clamp(dot(px[i] - fa, d) / dd, 0.0, 1.0) * 64.0; var best = u32(t / 64.0 * 15.0 + 0.5);
    if (best > 0u && abs(W[best - 1u] - t) < abs(W[best] - t)) { best -= 1u; } if (best < 15u && abs(W[best + 1u] - t) < abs(W[best] - t)) { best += 1u; }
    ix[i] = best;
  }
  if (ix[0] > 7u) { let s = e0; e0 = e1; e1 = s; for (var i = 0u; i < 16u; i++) { ix[i] = 15u - ix[i]; } }
  bits = array<u32, 4>(); pos = 0u; put(64u, 7u);
  for (var c = 0u; c < 4u; c++) { put(e0.c[c], 7u); put(e1.c[c], 7u); }
  put(e0.p, 1u); put(e1.p, 1u); put(ix[0], 3u); for (var i = 1u; i < 16u; i++) { put(ix[i], 4u); }
  let o = p.at + id.y * p.stride + id.x * 4u; for (var i = 0u; i < 4u; i++) { dst[o + i] = bits[i]; }
}`;

export const MOBILE = /* wgsl */`${LOAD}
// ASTC 4x4, one line per block, plain bits only: opaque blocks take three bits a pixel, the others two and an alpha of their own.
@compute @workgroup_size(8, 8) fn astc(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2u((p.w + 3u) / 4u, (p.h + 3u) / 4u); if (any(id.xy >= size)) { return; }
  load(id.xy); var low = 255.0; for (var i = 0u; i < 16u; i++) { low = min(low, px[i].a); }
  let opaque = low > 254.5; let n = select(2u, 3u, opaque); let top = select(3.0, 7.0, opaque); let l = fit(top);
  var a = vec4u(round(l.a)); var b = vec4u(round(l.b));
  if (a.r + a.g + a.b > b.r + b.g + b.b) { let t = a; a = b; b = t; }                      // the brighter end comes second, otherwise the chip reads another code
  bits = array<u32, 4>(); pos = 0u; put(select(0x42u, 0x53u, opaque), 13u); put(select(12u, 8u, opaque), 4u);
  for (var c = 0u; c < select(4u, 3u, opaque); c++) { put(a[c], 8u); put(b[c], 8u); }
  let fa = vec4f(a); let d = vec4f(b) - fa; let dd = max(dot(d, d), 1e-6);
  for (var i = 0u; i < 16u; i++) { let k = u32(clamp(dot(px[i] - fa, d) / dd, 0.0, 1.0) * top + 0.5); pos = 128u - n * (i + 1u); put(reverseBits(k) >> (32u - n), n); }   // steps run down from the last bit
  let o = p.at + id.y * p.stride + id.x * 4u; for (var i = 0u; i < 4u; i++) { dst[o + i] = bits[i]; }
}

// EAC: one channel, a middle value and eight offsets out of a table
const T = array<array<f32, 8>, 6>(
  array<f32, 8>(-3.0, -6.0, -9.0, -15.0, 2.0, 5.0, 8.0, 14.0), array<f32, 8>(-2.0, -5.0, -8.0, -13.0, 1.0, 4.0, 7.0, 12.0), array<f32, 8>(-2.0, -4.0, -6.0, -13.0, 1.0, 3.0, 5.0, 12.0),
  array<f32, 8>(-2.0, -5.0, -7.0, -10.0, 1.0, 4.0, 6.0, 9.0), array<f32, 8>(-1.0, -2.0, -3.0, -10.0, 0.0, 1.0, 2.0, 9.0), array<f32, 8>(-3.0, -5.0, -7.0, -9.0, 2.0, 4.0, 6.0, 8.0));
const NAME = array<u32, 6>(0u, 2u, 3u, 11u, 13u, 15u);
fn big(v: u32) -> u32 { return (v >> 24u) | ((v >> 8u) & 0xff00u) | ((v << 8u) & 0xff0000u) | (v << 24u); }
fn eac1(ch: u32) -> vec2u {
  var lo = 255.0; var hi = 0.0; for (var i = 0u; i < 16u; i++) { let v = px[i][ch]; lo = min(lo, v); hi = max(hi, v); }
  var best = 1e9; var out = vec2u(0u);
  for (var k = 0u; k < 6u; k++) {
    var t = T[k]; let reach = t[7] - t[3]; let m = clamp(ceil((hi - lo) / reach - 0.35), 1.0, 15.0); let base = clamp(round((hi + lo) * 0.5 - m * (t[7] + t[3]) * 0.5), 0.0, 255.0);
    var err = 0.0; var code = vec2u((u32(base) << 24u) | (u32(m) << 20u) | (NAME[k] << 16u), 0u);
    for (var i = 0u; i < 16u; i++) {
      let v = px[(i & 3u) * 4u + (i >> 2u)][ch]; var e = 1e9; var j = 0u;                      // pixels run down the columns
      for (var q = 0u; q < 8u; q++) { let w = clamp(base + t[q] * m, 0.0, 255.0) - v; if (w * w < e) { e = w * w; j = q; } }
      err += e; let bit = 45u - i * 3u; if (bit >= 32u) { code.x |= j << (bit - 32u); } else { code.y |= j << bit; if (bit > 29u) { code.x |= j >> (32u - bit); } }
    }
    if (err < best) { best = err; out = code; }
  }
  return vec2u(big(out.x), big(out.y));
}
@compute @workgroup_size(8, 8) fn eac(@builtin(global_invocation_id) id: vec3u) {
  let size = vec2u((p.w + 3u) / 4u, (p.h + 3u) / 4u); if (any(id.xy >= size)) { return; }
  load(id.xy); let o = p.at + id.y * p.stride + id.x * 4u; let r = eac1(0u); let g = eac1(1u); dst[o] = r.x; dst[o + 1u] = r.y; dst[o + 2u] = g.x; dst[o + 3u] = g.y;
}`;

export interface TextureBank {
  /** `cards`: where in the picture the far trees are, see `lift` in gl/pack.ts. */
  upload(img: ImageBitmap, kind: TexKind, label: string, maxSize?: number, cards?: readonly number[] | null): GPUTexture;
  /** The same with WebGL: the picture becomes a layer of a texture that holds many of its size. */
  shelve(img: ImageBitmap, kind: TexKind, label: string, maxSize?: number, cards?: readonly number[] | null): Place;
  /** A white one, for a surface that has no picture. */ blank(): Place;
  /** The same while the game runs: first the picture goes to the card, then its smaller levels are made, then it is packed, each in a picture of its own. */
  shelveSlowly(img: ImageBitmap, kind: TexKind, label: string, chores: Chores, cards?: readonly number[] | null): Promise<Place>;
  /** Same-size images into the layers of one array texture, not compressed (all four channels carry separate data). */
  array(imgs: ImageBitmap[], srgb: boolean, label: string): GPUTexture;
  /** An ImageBitmap as it is, with mips. */
  plain(img: ImageBitmap, format: 'rgba8unorm' | 'rgba8unorm-srgb', label: string, mips?: boolean): GPUTexture;
  solid(r: number, g: number, b: number, a?: number): GPUTexture;
  bytes(): number;
}

export function textureBank(g: Gpu): TextureBank {
  let used = 0; const solids = new Map<string, GPUTexture>(), way = g.pack; let white: Place | null = null;
  const maker = way && g.device.createShaderModule({ label: way, code: way === 'bc' ? BC : MOBILE }), make = (entry: string): ComputePass | null => (maker ? computePass(g, entry, maker, ['tex-uf', 'write', 'uniform'], [], entry) : null);
  const forNormals = make(way === 'bc' ? 'bc5' : 'eac'), forColours = make(way === 'bc' ? 'bc7' : 'astc');
  const packed = (kind: TexKind, srgb: boolean): GPUTextureFormat => (kind === 'normal' ? (way === 'bc' ? 'bc5-rg-unorm' : 'eac-rg11unorm') : way === 'bc' ? (srgb ? 'bc7-rgba-unorm-srgb' : 'bc7-rgba-unorm') : srgb ? 'astc-4x4-unorm-srgb' : 'astc-4x4-unorm');
  const scaleDown = (img: ImageBitmap, max: number): [number, number, number] => { let w = img.width, h = img.height, skip = 0; while (Math.max(w, h) > max) { w >>= 1; h >>= 1; skip++; } return [w, h, skip]; };

  /** A picture on the card with room for its smaller levels, which are still empty. */
  function bare(img: ImageBitmap, format: 'rgba8unorm' | 'rgba8unorm-srgb', label: string, mips: boolean, extra = 0): GPUTexture {
    const w = img.width, h = img.height, t = g.device.createTexture({ label, size: [w, h], format, usage: T.sampled | T.copyDst | T.target | extra, mipLevelCount: mips ? mipCount(w, h) : 1, viewFormats: ['rgba8unorm', 'rgba8unorm-srgb'] });
    g.queue.copyExternalImageToTexture({ source: img }, { texture: t, premultipliedAlpha: false, colorSpace: 'srgb' }, [w, h]); used += w * h * 4 * (mips ? 1.33 : 1); return t;
  }
  function plain(img: ImageBitmap, format: 'rgba8unorm' | 'rgba8unorm-srgb', label: string, mips = true, kind: 'colour' | 'normal' | 'cut' = 'colour', extra = 0, cards: readonly number[] | null = null) {
    const t = bare(img, format, label, mips, extra); if (cards && g.gl) lift(g, t, cards); if (mips) generateMips(g, t, kind); return t;
  }
  const way_ = (img: ImageBitmap, kind: TexKind, maxSize: number) => { const srgb = kind === 'color' || kind === 'color-cut', [w, h, skip] = scaleDown(img, maxSize); return { srgb, w, h, skip, fmt: srgb ? 'rgba8unorm-srgb' : 'rgba8unorm', mk: kind === 'normal' ? 'normal' : kind === 'color-cut' ? 'cut' : 'colour' } as const; };

  return {
    plain, bytes: () => used,
    solid(r, gg, b, a = 255) {
      const k = [r, gg, b, a].join(); let t = solids.get(k);
      if (!t) solids.set(k, t = dataTexture(g, `solid ${k}`, 1, 1, 'rgba8unorm', new Uint8Array([r, gg, b, a]), 4)); return t;
    },
    array(imgs, srgb, label) {
      const w = imgs[0].width, h = imgs[0].height, t = g.device.createTexture({ label, size: [w, h, imgs.length], format: srgb ? 'rgba8unorm-srgb' : 'rgba8unorm', usage: T.sampled | T.copyDst | T.target, mipLevelCount: mipCount(w, h) });
      // WebGL cannot look at one layer alone: every picture gets its levels by itself and is copied into its layer
      if (g.gl) imgs.forEach((im, i) => { const one = plain(im, t.format as 'rgba8unorm', label), e = g.device.createCommandEncoder(); for (let m = 0; m < t.mipLevelCount; m++) e.copyTextureToTexture({ texture: one, mipLevel: m }, { texture: t, mipLevel: m, origin: [0, 0, i] }, [Math.max(1, w >> m), Math.max(1, h >> m)]); g.queue.submit([e.finish()]); one.destroy(); used -= w * h * 4 * 1.33; });
      else { imgs.forEach((im, i) => g.queue.copyExternalImageToTexture({ source: im }, { texture: t, origin: [0, 0, i], premultipliedAlpha: false }, [w, h])); generateMips(g, t, 'colour'); }
      used += w * h * 4 * 1.33 * imgs.length; return t;
    },
    shelve(img, kind, label, maxSize = 4096, cards = null) { // whoever needs WebGL has little memory, and the picture has been made small before it came here
      if (Math.max(img.width, img.height) > maxSize) console.warn(`${label} is larger than ${maxSize}`); const srgb = kind === 'color' || kind === 'color-cut', { width: w, height: h } = img, at = shelvesOf(g).put(plain(img, srgb ? 'rgba8unorm-srgb' : 'rgba8unorm', label, true, kind === 'normal' ? 'normal' : kind === 'color-cut' ? 'cut' : 'colour', 0, cards), kind === 'normal', srgb, label);
      used -= w * h * (4 - g.gl!.each(at.tex.format)) * 1.33; return at;
    },
    blank: () => white ??= shelvesOf(g).put(dataTexture(g, 'white', 4, 4, 'rgba8unorm-srgb', new Uint8Array(64).fill(255), 4), false, true, 'white'),
    async shelveSlowly(img, kind, label, chores, cards = null) {
      const { srgb, fmt, w, h, mk } = way_(img, kind, 4096); await chores.whole(); const src = bare(img, fmt, label, true); if (cards) await liftLater(g, src, cards); await chores.whole(); generateMips(g, src, mk);
      const at = await shelvesOf(g).putSlowly(src, kind === 'normal', srgb, chores); used -= w * h * (4 - g.gl!.each(at.tex.format)) * 1.33; return at;
    },
    upload(img, kind, label, maxSize = 4096, cards = null) {
      const { srgb, fmt, w, h, skip, mk } = way_(img, kind, maxSize);
      if (!way || w % 4 || h % 4) {
        const t = plain(img, fmt, label, true, mk, T.copySrc, cards); if (!skip) return t;
        const s = g.device.createTexture({ label, size: [w, h], format: fmt, usage: T.sampled | T.copyDst, mipLevelCount: t.mipLevelCount - skip }), e = g.device.createCommandEncoder();
        for (let i = 0; i < s.mipLevelCount; i++) e.copyTextureToTexture({ texture: t, mipLevel: i + skip }, { texture: s, mipLevel: i }, [Math.max(1, w >> i), Math.max(1, h >> i)]);
        g.queue.submit([e.finish()]); t.destroy(); return s;
      }
      const src = plain(img, fmt, label, true, mk), pass = kind === 'normal' ? forNormals! : forColours!, mips = src.mipLevelCount - skip; used -= img.width * img.height * 4 * 1.33;
      const levels = Array.from({ length: mips }, (_, i) => { const mw = Math.max(1, w >> i), mh = Math.max(1, h >> i), bw = (mw + 3) >> 2, bh = (mh + 3) >> 2; return { mw, mh, bw, bh, row: Math.ceil(bw * 16 / 256) * 256, at: 0 }; });
      let total = 0; for (const l of levels) { l.at = total; total += l.row * l.bh; }
      const out = buffer(g, 'packed', total, U.storage | U.copySrc), enc = g.device.createCommandEncoder(), temp: GPUBuffer[] = [out];
      const cp = enc.beginComputePass(); cp.setPipeline(pass.pipeline);
      levels.forEach((l, i) => {
        const u = buffer(g, 'level', new Uint32Array([l.mw, l.mh, l.row / 4, l.at / 4]), U.uniform); temp.push(u);
        cp.setBindGroup(0, pass.bind([src.createView({ format: 'rgba8unorm', baseMipLevel: i + skip, mipLevelCount: 1 }), out, u])); cp.dispatchWorkgroups(Math.ceil(l.bw / 8), Math.ceil(l.bh / 8));
      });
      cp.end();
      const t = g.device.createTexture({ label, size: [w, h], format: packed(kind, srgb), usage: T.sampled | T.copyDst, mipLevelCount: mips });
      levels.forEach((l, i) => enc.copyBufferToTexture({ buffer: out, offset: l.at, bytesPerRow: l.row, rowsPerImage: l.bh }, { texture: t, mipLevel: i }, [l.bw * 4, l.bh * 4]));
      g.queue.submit([enc.finish()]); src.destroy(); temp.forEach(b => b.destroy());
      used += w * h * 1.33; return t;
    },
  };
}
