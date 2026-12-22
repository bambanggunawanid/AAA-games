/** Texture upload: decode, linear-light mips, and block compression on the GPU (BC7 mode 6, BC5) to keep video memory in check. */
import { type Gpu, T, U, buffer, computePass, generateMips, mipCount, dataTexture, type ComputePass } from './gpu.ts';

export type TexKind = 'color' | 'color-cut' | 'normal' | 'data';

const BC = /* wgsl */`
struct P { w: u32, h: u32, stride: u32, at: u32 }
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;
@group(0) @binding(2) var<uniform> p: P;
var<private> px: array<vec4f, 16>;
fn load(b: vec2u) { for (var i = 0u; i < 16u; i++) { let c = min(b * 4u + vec2u(i & 3u, i >> 2u), vec2u(p.w, p.h) - 1u); px[i] = textureLoad(src, vec2i(c), 0) * 255.0; } }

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
var<private> bits: array<u32, 4>; var<private> pos: u32;
fn put(v: u32, n: u32) { let i = pos >> 5u; let s = pos & 31u; bits[i] |= v << s; if (s + n > 32u) { bits[i + 1u] |= v >> (32u - s); } pos += n; }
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
  var mean = vec4f(0.0); for (var i = 0u; i < 16u; i++) { mean += px[i]; } mean /= 16.0;
  var m = mat4x4f(); for (var i = 0u; i < 16u; i++) { let d = px[i] - mean; m[0] += d * d.x; m[1] += d * d.y; m[2] += d * d.z; m[3] += d * d.w; }
  var axis = vec4f(1.0, 1.1, 0.9, 0.3);
  for (var k = 0u; k < 6u; k++) { let v = m * axis; let l = max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))); if (l < 1e-6) { break; } axis = v / l; }
  axis = normalize(axis);
  var lo = 1e9; var hi = -1e9; for (var i = 0u; i < 16u; i++) { let t = dot(px[i] - mean, axis); lo = min(lo, t); hi = max(hi, t); }
  var a = clamp(mean + axis * lo, vec4f(0.0), vec4f(255.0)); var b = clamp(mean + axis * hi, vec4f(0.0), vec4f(255.0));
  // one least-squares pass over the chosen steps
  { var aa = 0.0; var ab = 0.0; var bb = 0.0; var ax = vec4f(0.0); var bx = vec4f(0.0); let d = b - a; let dd = dot(d, d);
    if (dd > 1.0) {
      for (var i = 0u; i < 16u; i++) { let t = round(clamp(dot(px[i] - a, d) / dd, 0.0, 1.0) * 15.0) / 15.0; let u = 1.0 - t; aa += u * u; ab += u * t; bb += t * t; ax += px[i] * u; bx += px[i] * t; }
      let det = aa * bb - ab * ab;
      if (det > 1e-4) { a = clamp((ax * bb - bx * ab) / det, vec4f(0.0), vec4f(255.0)); b = clamp((bx * aa - ax * ab) / det, vec4f(0.0), vec4f(255.0)); }
    } }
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

export interface TextureBank {
  upload(img: ImageBitmap, kind: TexKind, label: string, maxSize?: number): GPUTexture;
  /** Same-size images into the layers of one array texture, not compressed (all four channels carry separate data). */
  array(imgs: ImageBitmap[], srgb: boolean, label: string): GPUTexture;
  /** An ImageBitmap as it is, with mips. */
  plain(img: ImageBitmap, format: 'rgba8unorm' | 'rgba8unorm-srgb', label: string, mips?: boolean): GPUTexture;
  solid(r: number, g: number, b: number, a?: number): GPUTexture;
  bytes(): number;
}

export function textureBank(g: Gpu): TextureBank {
  let used = 0, bc5: ComputePass | null = null, bc7: ComputePass | null = null; const solids = new Map<string, GPUTexture>();
  if (g.bc) { const m = g.device.createShaderModule({ label: 'bc', code: BC }); bc5 = computePass(g, 'bc5', m, ['tex-uf', 'write', 'uniform'], [], 'bc5'); bc7 = computePass(g, 'bc7', m, ['tex-uf', 'write', 'uniform'], [], 'bc7'); }
  const scaleDown = (img: ImageBitmap, max: number): [number, number, number] => { let w = img.width, h = img.height, skip = 0; while (Math.max(w, h) > max) { w >>= 1; h >>= 1; skip++; } return [w, h, skip]; };

  function plain(img: ImageBitmap, format: 'rgba8unorm' | 'rgba8unorm-srgb', label: string, mips = true, kind: 'colour' | 'normal' | 'cut' = 'colour', extra = 0) {
    const w = img.width, h = img.height, t = g.device.createTexture({ label, size: [w, h], format, usage: T.sampled | T.copyDst | T.target | extra, mipLevelCount: mips ? mipCount(w, h) : 1, viewFormats: ['rgba8unorm', 'rgba8unorm-srgb'] });
    g.queue.copyExternalImageToTexture({ source: img }, { texture: t, premultipliedAlpha: false, colorSpace: 'srgb' }, [w, h]);
    if (mips) generateMips(g, t, kind);
    used += w * h * 4 * (mips ? 1.33 : 1);
    return t;
  }

  return {
    plain, bytes: () => used,
    solid(r, gg, b, a = 255) {
      const k = [r, gg, b, a].join(); let t = solids.get(k);
      if (!t) solids.set(k, t = dataTexture(g, `solid ${k}`, 1, 1, 'rgba8unorm', new Uint8Array([r, gg, b, a]), 4)); return t;
    },
    array(imgs, srgb, label) {
      const w = imgs[0].width, h = imgs[0].height, t = g.device.createTexture({ label, size: [w, h, imgs.length], format: srgb ? 'rgba8unorm-srgb' : 'rgba8unorm', usage: T.sampled | T.copyDst | T.target, mipLevelCount: mipCount(w, h) });
      imgs.forEach((im, i) => g.queue.copyExternalImageToTexture({ source: im }, { texture: t, origin: [0, 0, i], premultipliedAlpha: false }, [w, h]));
      generateMips(g, t, 'colour'); used += w * h * 4 * 1.33 * imgs.length; return t;
    },
    upload(img, kind, label, maxSize = 4096) {
      const srgb = kind === 'color' || kind === 'color-cut', fmt = srgb ? 'rgba8unorm-srgb' : 'rgba8unorm', [w, h, skip] = scaleDown(img, maxSize);
      const mk = kind === 'normal' ? 'normal' : kind === 'color-cut' ? 'cut' : 'colour';
      if (!g.bc || w % 4 || h % 4) {
        const t = plain(img, fmt, label, true, mk, T.copySrc); if (!skip) return t;
        const s = g.device.createTexture({ label, size: [w, h], format: fmt, usage: T.sampled | T.copyDst, mipLevelCount: t.mipLevelCount - skip }), e = g.device.createCommandEncoder();
        for (let i = 0; i < s.mipLevelCount; i++) e.copyTextureToTexture({ texture: t, mipLevel: i + skip }, { texture: s, mipLevel: i }, [Math.max(1, w >> i), Math.max(1, h >> i)]);
        g.queue.submit([e.finish()]); t.destroy(); return s;
      }
      const src = plain(img, fmt, label, true, mk), pass = kind === 'normal' ? bc5! : bc7!, mips = src.mipLevelCount - skip; used -= img.width * img.height * 4 * 1.33;
      const levels = Array.from({ length: mips }, (_, i) => { const mw = Math.max(1, w >> i), mh = Math.max(1, h >> i), bw = (mw + 3) >> 2, bh = (mh + 3) >> 2; return { mw, mh, bw, bh, row: Math.ceil(bw * 16 / 256) * 256, at: 0 }; });
      let total = 0; for (const l of levels) { l.at = total; total += l.row * l.bh; }
      const out = buffer(g, 'bc out', total, U.storage | U.copySrc), enc = g.device.createCommandEncoder(), temp: GPUBuffer[] = [out];
      const cp = enc.beginComputePass(); cp.setPipeline(pass.pipeline);
      levels.forEach((l, i) => {
        const u = buffer(g, 'bc p', new Uint32Array([l.mw, l.mh, l.row / 4, l.at / 4]), U.uniform); temp.push(u);
        cp.setBindGroup(0, pass.bind([src.createView({ format: 'rgba8unorm', baseMipLevel: i + skip, mipLevelCount: 1 }), out, u])); cp.dispatchWorkgroups(Math.ceil(l.bw / 8), Math.ceil(l.bh / 8));
      });
      cp.end();
      const t = g.device.createTexture({ label, size: [w, h], format: kind === 'normal' ? 'bc5-rg-unorm' : srgb ? 'bc7-rgba-unorm-srgb' : 'bc7-rgba-unorm', usage: T.sampled | T.copyDst, mipLevelCount: mips });
      levels.forEach((l, i) => enc.copyBufferToTexture({ buffer: out, offset: l.at, bytesPerRow: l.row, rowsPerImage: l.bh }, { texture: t, mipLevel: i }, [l.bw * 4, l.bh * 4]));
      g.queue.submit([enc.finish()]); src.destroy(); temp.forEach(b => b.destroy());
      used += w * h * 1.33; return t;
    },
  };
}
