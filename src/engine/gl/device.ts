/** The part of WebGPU that the light way of drawing uses, over WebGL 2, for phones and browsers without WebGPU. The engine calls it as if it were the real one.
 *
 *  Everything is done at once: there are no lists of commands, so whatever a pass needs has to be written before it draws. No compute, no storage buffers:
 *  tables are textures of floats (see gl/patch.ts), things are chosen and grass is planted in JavaScript. Pictures lie in memory as with WebGPU, first row on top,
 *  because all passes but the last one draw upside down; that is also why front and back change places. Every call to WebGL costs a phone some millionths of a second in the page and more in its
 *  driver, so whatever is bound stays bound: a texture or uniform buffer gets a unit or slot when it is first asked for, all programs that read it look there, and there is room for nearly all of them (`seat`). */
import type { Gpu } from '../gpu.ts';
import { type Stage, type Translator, openTranslator } from './naga.ts';
import { TABLE_WIDTH, finishGl, patchGl } from './patch.ts';
import type { Batch } from './pieces.ts';

type GL = WebGL2RenderingContext;
const INDEX = 16, VERTEX = 32, UNIFORM = 64, STORAGE = 128, READ = 1;                    // bits of GPUBufferUsage
const RING = 3;

export interface Buf { label: string; size: number; gl: WebGLBuffer | null; target: number; /** A table: one texture, or a few in turn for those that are written every frame. */ table: WebGLTexture[] | null; now: number; rows: number; stream: boolean; /** A table of whole numbers, one in each texel, and not of four floats. */ whole: boolean; /** The texture unit where shaders read the table: it is written there too. */ unit: number; /** Read back: pixels on their way, then their bytes. */ pbo: WebGLBuffer | null; way: Way | null; bytes: ArrayBuffer | null; dead: boolean; destroy(): void; mapAsync(): Promise<void>; getMappedRange(): ArrayBuffer; unmap(): void }
interface Way { w: number; h: number; row: number; /** Brighter than white: squeezed into bytes on the way. */ bright: boolean; format: string }
interface Tex { label: string; width: number; height: number; depthOrArrayLayers: number; mipLevelCount: number; format: GPUTextureFormat; sampleCount: number; gl: WebGLTexture | null; rb: WebGLRenderbuffer | null; target: number; whole: View | null; frames: WebGLFramebuffer[]; bytes: number; createView(d?: GPUTextureViewDescriptor): View; destroy(): void }
interface Tex { /** Its levels are drawn into again and again, so their frames stay (rings.ts). */ kept?: boolean }
interface View { tex: Tex; mip: number; mips: number; layer: number; fbos: Map<View | null, WebGLFramebuffer> | null; screen: boolean }
interface Samp { sampler: WebGLSampler }
/** What lies behind a number of a group: `k` 0 uniform block, 1 texture, 2 table, 3 sampler. */
interface Slot { k: number; at: number; buf: Buf | null; offset: number; bytes: number; view: View | null; samp: WebGLSampler | null }
interface Group { by: (Slot | undefined)[] }
/** Something a program reads: its number in the group, and the texture unit or uniform slot where it is. */
interface Use { at: number; to: number }
/** A texture of a program: its group, its number and unit, where the two shaders keep the unit, and which sampler reads it (group < 0: none). */
interface Image { set: number; use: Use; where: WebGLUniformLocation[]; group: number; sb: number; /** The kind of sampler, as GLSL calls it. */ like?: string }
interface Attr { loc: number; n: number; type: number; norm: boolean; int: boolean; at: number }
interface Arrays { slots: { stride: number; each: number; attrs: Attr[] }[]; /** Some of it goes on once for every instance. */ many: boolean; made: Vao[]; last: Vao | null }
interface Vao { vao: WebGLVertexArrayObject; b: (Buf | null)[]; ib: Buf | null; at: number[] }
/** Pipelines with the same shaders share one of these, so whatever a program holds is remembered here and never with a pipeline. */
interface Program {
  gl: WebGLProgram; vs: WebGLShader; fs: WebGLShader; stages: (Stage | null)[]; /** The driver took it; null before it was asked. */ works: boolean | null; /** What the driver said against it. */ why: string;
  images: Image[]; /** By group. */ uses: Use[][]; /** The layouts of its groups: what has the same layout and number is the same thing in every program. */ layouts: readonly unknown[]; /** All its textures have a unit. */ seated: boolean; first: WebGLUniformLocation | null; /** The number of the first instance that it holds now. */ from: number;
}
interface Pipe { label: string; own: Program; arrays: Arrays; mode: number; test: number; mask: boolean; cull: boolean; ccw: boolean; bias: number; slope: number; blend: number[] | null; colour: number; cover: boolean; /** Draws into the picture itself, or into a shadow map. */ into?: 'picture' | 'shadow' }
/** What the engine may ask beyond WebGPU. */
export interface Extra {
  /** Loads the translator; nothing can be compiled before. */
  open(file: ArrayBuffer): Promise<void>;
  /** Rewrites a shader of the light way for WebGL. `coarser`: how many levels the pictures of leaves are short of those with WebGPU. */ patch(code: string, coarser?: number): string;
  /** Waits until everything asked for so far is compiled, and says what went wrong. What `spare` names may be missing: better a ride without it than none. */
  settled(spare?: RegExp): Promise<void>;
  /** Stands in for the canvas's context of WebGPU. */ readonly context: GPUCanvasContext;
  /** Bytes in buffers, textures and whatever is drawn anew in every picture. */ memory(): { buffers: number; textures: number; targets: number };
  /** Whether textures can have this format, and how many bytes a pixel takes. */ knows(format: GPUTextureFormat): boolean; each(format: GPUTextureFormat): number;
  /** Takes a picture of four whole numbers a pixel for the blocks of one level of a compressed texture, or of one of its layers. */ blocks(from: GPUTexture, to: GPUTexture, level: number, layer?: number): void;
  /** Whether one call can draw many pieces (WEBGL_multi_draw), see `drawIndexedIndirect`. */ readonly many: boolean;
  /** Writes a rectangle of a table, in texels of four numbers. */ inset(to: GPUBuffer, x: number, y: number, w: number, h: number, from: Float32Array): void;
  /** The pixels of an rgba8 picture or a piece of it, at once. The card has to finish everything first, so this is for tests while loading. */ read(t: GPUTexture, x?: number, y?: number, w?: number, h?: number): Uint8Array;
  /** The same without waiting for the card. */ readLater(t: GPUTexture, x: number, y: number, w: number, h: number): Promise<Uint8Array>;
  /** Whether these two can be drawn at the same time. */ both(a: GPUTextureView, b: GPUTextureView): boolean;
  readonly gl: GL; readonly names: string;
}

/** Bits of a half float. */
const f32 = new Float32Array(1), i32 = new Int32Array(f32.buffer);
export function toHalf(v: number): number { f32[0] = v; const x = i32[0], s = (x >>> 16) & 0x8000, m = x & 0x7fffff, e = ((x >>> 23) & 255) - 112; if (e >= 31) return s | 0x7bff; if (e <= 0) return e < -10 ? s : s | ((m | 0x800000) >> (14 - e)); return s | (e << 10) | (m >> 13); }
/** Not every phone lets one read pictures brighter than white, so they are squeezed into bytes (`SQUEEZE`), and this undoes it. */
export const fromByte = (v: number): number => { const e = Math.min(v / 255, 0.9925); return e * e / (1 - e * e); };
const CORNERS = '#version 300 es\nvoid main() { gl_Position = vec4(vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)) * 2.0 - 1.0, 0.0, 1.0); }', SQUEEZE = '#version 300 es\nprecision highp float; uniform highp sampler2D t; out vec4 o; void main() { vec3 c = max(texelFetch(t, ivec2(gl_FragCoord.xy), 0).rgb, vec3(0.0)); o = vec4(sqrt(c / (1.0 + c)), 1.0); }';
/** Pixels as four floats become what the format looks like in memory, with rows of `row` bytes. */
export function repack(px: Float32Array, w: number, h: number, row: number, format: string, out: ArrayBuffer): void {
  const u = new Uint32Array(out), p = (v: number) => toHalf(v > 0 ? v : 0);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const i = (y * w + x) * 4;
    if (format === 'rg11b10ufloat') u[y * row / 4 + x] = ((p(px[i]) >> 4) | ((p(px[i + 1]) >> 4) << 11) | ((p(px[i + 2]) >> 5) << 22)) >>> 0;
    else { const o = y * row / 4 + x * 2; u[o] = (toHalf(px[i]) | (toHalf(px[i + 1]) << 16)) >>> 0; u[o + 1] = (toHalf(px[i + 2]) | (toHalf(px[i + 3]) << 16)) >>> 0; }
  }
}

interface Multi { multiDrawElementsInstancedWEBGL(mode: number, corners: Int32Array, a: number, type: number, bytes: Int32Array, b: number, times: Int32Array, c: number, n: number): void }
/** Nobody has tried many draws with one call on every phone, and a mistake there would take whole trees and people away. So three points are drawn with it first: the first piece twice, the last one once, and the one between them not at all.
 *  Whoever comes too often or uncalled paints the first point black. */
const POINTS = '#version 300 es\nflat out float ok; void main() { int t = gl_VertexID / 3, k = gl_VertexID % 3; bool good = t == 0 ? gl_InstanceID < 2 : t == 2 && gl_InstanceID < 1; ok = good ? 1.0 : 0.0; vec2 c = vec2(good ? (t == 0 ? float(gl_InstanceID) : 2.0) : 0.0, 0.0) + (k == 1 ? vec2(1.6, 0.0) : k == 2 ? vec2(0.0, 1.6) : vec2(0.0)); gl_Position = vec4(c.x / 1.5 - 1.0, c.y * 2.0 - 1.0, 0.0, 1.0); }', INK = '#version 300 es\nprecision mediump float; flat in float ok; out vec4 o; void main() { o = vec4(vec3(ok), 1.0); }';
function trusted(gl: GL, x: Multi | null): Multi | null {
  if (!x) return null; const p = gl.createProgram()!, t = gl.createTexture(), f = gl.createFramebuffer(), b = gl.createBuffer(), px = new Uint8Array(12); for (const [k, c] of [[gl.VERTEX_SHADER, POINTS], [gl.FRAGMENT_SHADER, INK]] as const) { const s = gl.createShader(k)!; gl.shaderSource(s, c); gl.compileShader(s); gl.attachShader(p, s); gl.deleteShader(s); } gl.linkProgram(p);
  gl.bindTexture(gl.TEXTURE_2D, t); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, 3, 1); gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); gl.bindTexture(gl.TEXTURE_2D, null); gl.viewport(0, 0, 3, 1); gl.clearColor(0, 0, 0, 1); gl.clear(gl.COLOR_BUFFER_BIT);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, b); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, Uint32Array.of(0, 1, 2, 3, 4, 5, 6, 7, 8), gl.STATIC_DRAW); gl.useProgram(p); x.multiDrawElementsInstancedWEBGL(gl.TRIANGLES, Int32Array.of(3, 3), 0, gl.UNSIGNED_INT, Int32Array.of(0, 24), 0, Int32Array.of(2, 1), 0, 2); gl.readPixels(0, 0, 3, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
  gl.useProgram(null); gl.clearColor(0, 0, 0, 0); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, null); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.deleteFramebuffer(f); gl.deleteTexture(t); gl.deleteBuffer(b); gl.deleteProgram(p); if (px.every(v => v === 255)) return x; for (let i = 0; i < 9 && gl.getError(); i++) { /* whatever went wrong here is no fault of the game */ } console.warn('many draws with one call go wrong here, so they are made one by one:', px.join()); return null;
}

/** `only`: which kinds of compression may be used, for tests; as in createGpu. */
export function createGl(canvas: HTMLCanvasElement, onError: (msg: string, outOfMemory: boolean) => void, plain = false, only?: 'mobile' | 'none'): Gpu | null {
  const context = canvas.getContext('webgl2', { alpha: false, antialias: false, depth: false, stencil: false, premultipliedAlpha: true, preserveDrawingBuffer: false, powerPreference: 'high-performance' }) as GL | null; if (!context) return null; const gl: GL = context;
  // pictures brighter than white: small numbers where they can be drawn into, else those with sixteen bits
  const draws = (internal: number): boolean => { const t = gl.createTexture(), f = gl.createFramebuffer(); gl.bindTexture(gl.TEXTURE_2D, t); gl.texStorage2D(gl.TEXTURE_2D, 1, internal, 4, 4); gl.bindFramebuffer(gl.FRAMEBUFFER, f); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0); const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE; gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.bindTexture(gl.TEXTURE_2D, null); gl.deleteFramebuffer(f); gl.deleteTexture(t); return ok; };
  const all16 = gl.getExtension('EXT_color_buffer_float'), half = gl.getExtension('EXT_color_buffer_half_float'); if ((!all16 && !half) || !draws(gl.RGBA16F)) return null; const float = !!all16 && draws(gl.R11F_G11F_B10F);
  const clip = plain ? null : gl.getExtension('EXT_clip_control') as { LOWER_LEFT_EXT: number; ZERO_TO_ONE_EXT: number; clipControlEXT(origin: number, depth: number): void } | null, aniso = gl.getExtension('EXT_texture_filter_anisotropic'), beside = gl.getExtension('KHR_parallel_shader_compile') as { COMPLETION_STATUS_KHR: number } | null, who = gl.getExtension('WEBGL_debug_renderer_info');
  if (clip) clip.clipControlEXT(clip.LOWER_LEFT_EXT, clip.ZERO_TO_ONE_EXT); const names = String((who && gl.getParameter(who.UNMASKED_RENDERER_WEBGL)) || gl.getParameter(gl.RENDERER)), most = aniso ? gl.getParameter(aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT) as number : 1;
  const multi = plain ? null : trusted(gl, gl.getExtension('WEBGL_multi_draw') as Multi | null);
  const memory = { buffers: 0, textures: 0, targets: 0 }, opening: Pipe[] = []; let naga: Translator | null = null, gone = false;
  const FORMAT: Partial<Record<GPUTextureFormat, [internal: number, format: number, type: number, bytes: number]>> = {
    rgba8unorm: [gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, 4], 'rgba8unorm-srgb': [gl.SRGB8_ALPHA8, gl.RGBA, gl.UNSIGNED_BYTE, 4], bgra8unorm: [gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, 4], r8unorm: [gl.R8, gl.RED, gl.UNSIGNED_BYTE, 1], rg8unorm: [gl.RG8, gl.RG, gl.UNSIGNED_BYTE, 2],
    r16uint: [gl.R16UI, gl.RED_INTEGER, gl.UNSIGNED_SHORT, 2], r32float: [gl.R32F, gl.RED, gl.FLOAT, 4], rgba32uint: [gl.RGBA32UI, gl.RGBA_INTEGER, gl.UNSIGNED_INT, 16], r16float: [gl.R16F, gl.RED, gl.HALF_FLOAT, 2], rg16float: [gl.RG16F, gl.RG, gl.HALF_FLOAT, 4], rgba16float: [gl.RGBA16F, gl.RGBA, gl.HALF_FLOAT, 8], rg11b10ufloat: [gl.R11F_G11F_B10F, gl.RGB, gl.UNSIGNED_INT_10F_11F_11F_REV, 4], depth32float: [clip ? gl.DEPTH_COMPONENT32F : gl.DEPTH_COMPONENT24, gl.DEPTH_COMPONENT, clip ? gl.FLOAT : gl.UNSIGNED_INT, 4],
  };
  /** Four by four pixels in sixteen bytes. The first pair is what phones have, the second one computers. */
  const phone = only !== 'none', astc = phone ? gl.getExtension('WEBGL_compressed_texture_astc') : null, etc = phone ? gl.getExtension('WEBGL_compressed_texture_etc') as { COMPRESSED_RG11_EAC: number } | null : null, bptc = only ? null : gl.getExtension('EXT_texture_compression_bptc'), rgtc = only ? null : gl.getExtension('EXT_texture_compression_rgtc'), packed = (n: number): [number, number, number, number] => [n, 0, 0, 1];
  if (astc) { FORMAT['astc-4x4-unorm'] = packed(astc.COMPRESSED_RGBA_ASTC_4x4_KHR); FORMAT['astc-4x4-unorm-srgb'] = packed(astc.COMPRESSED_SRGB8_ALPHA8_ASTC_4x4_KHR); } if (etc) FORMAT['eac-rg11unorm'] = packed(etc.COMPRESSED_RG11_EAC);
  if (bptc) { FORMAT['bc7-rgba-unorm'] = packed(bptc.COMPRESSED_RGBA_BPTC_UNORM_EXT); FORMAT['bc7-rgba-unorm-srgb'] = packed(bptc.COMPRESSED_SRGB_ALPHA_BPTC_UNORM_EXT); } if (rgtc) FORMAT['bc5-rg-unorm'] = packed(rgtc.COMPRESSED_RED_GREEN_RGTC2_EXT);
  const how = (f: GPUTextureFormat) => { const x = FORMAT[f]; if (!x) throw new Error(`no ${f} in WebGL mode`); return x; };

  /* ---------- what is bound now ---------- */
  /** Every device has 32 units, phones of the last years have more: with 48 nothing has to share. As many slots for uniform buffers as every device has. */
  const SEATS = Math.min(48, gl.getParameter(gl.MAX_COMBINED_TEXTURE_IMAGE_UNITS) as number || 32), SLOTS = 24, flat: (WebGLTexture | null)[] = Array(SEATS).fill(null), deep: (WebGLTexture | null)[] = Array(SEATS).fill(null), samplers: (WebGLSampler | null)[] = Array(SEATS).fill(null), blocks: (WebGLBuffer | null)[] = Array(SLOTS).fill(null), blockAt = new Int32Array(SLOTS); let unit = -1, arrayBuffer: WebGLBuffer | null = null, vao: WebGLVertexArrayObject | null = null, program: WebGLProgram | null = null, /** undefined: not known, reading and drawing have different ones. */ frame: WebGLFramebuffer | null | undefined = null;
  const select = (u: number) => { if (unit !== u) gl.activeTexture(gl.TEXTURE0 + (unit = u)); };
  const texture = (u: number, target: number, t: WebGLTexture | null) => { const list = target === gl.TEXTURE_2D ? flat : deep; if (list[u] === t) return; select(u); gl.bindTexture(target, t); list[u] = t; };
  const sampler = (u: number, s: WebGLSampler | null) => { if (samplers[u] !== s) { gl.bindSampler(u, s); samplers[u] = s; } };
  const arrays = (b: WebGLBuffer | null) => { if (arrayBuffer !== b) { gl.bindBuffer(gl.ARRAY_BUFFER, b); arrayBuffer = b; } }, vertexArray = (v: WebGLVertexArrayObject | null) => { if (vao !== v) { gl.bindVertexArray(v); vao = v; } }, target = (f: WebGLFramebuffer | null) => { if (frame !== f) { gl.bindFramebuffer(gl.FRAMEBUFFER, f); frame = f; } };
  /** Makes a buffer the one that is written to, without touching what draws. */
  const reach = (b: Buf) => { if (b.target === gl.ELEMENT_ARRAY_BUFFER) vertexArray(null); if (b.target === gl.ARRAY_BUFFER) arrays(b.gl); else gl.bindBuffer(b.target, b.gl); };
  /** The last unit is for work on textures. */
  const WORK = SEATS - 1, work = (t: Tex) => { texture(WORK, t.target, t.gl); select(WORK); };
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.pixelStorei(gl.PACK_ALIGNMENT, 1); gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false); gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.disable(gl.DITHER);

  /* ---------- buffers and tables ---------- */
  const all = new Set<Arrays>();
  function createBuffer({ label = '', size, usage, stream = false, whole = false }: GPUBufferDescriptor & { stream?: boolean; whole?: boolean }): Buf {
    const b: Buf = {
      label, size, gl: null, target: usage & INDEX ? gl.ELEMENT_ARRAY_BUFFER : usage & UNIFORM ? gl.UNIFORM_BUFFER : gl.ARRAY_BUFFER, table: null, now: 0, rows: 0, stream, whole, unit: -1, pbo: null, way: null, bytes: null, dead: false,
      destroy() {
        if (b.dead) return; b.dead = true; if (b.gl) { memory.buffers -= size; if (arrayBuffer === b.gl) arrayBuffer = null; for (const a of all) { a.made = a.made.filter(v => { if (v.ib !== b && !v.b.includes(b)) return true; if (vao === v.vao) vao = null; gl.deleteVertexArray(v.vao); return false; }); a.last = null; } blocks.forEach((x, i) => { if (x === b.gl) blocks[i] = null; }); gl.deleteBuffer(b.gl); }
        if (b.table) { memory.textures -= b.rows * TABLE_WIDTH * (whole ? 4 : 16) * b.table.length; for (const t of b.table) { flat.forEach((x, i) => { if (x === t) flat[i] = null; }); gl.deleteTexture(t); } } if (b.pbo) gl.deleteBuffer(b.pbo);
      },
      async mapAsync() {
        const w = b.way; if (!w) throw new Error(`nothing was copied into ${label}`); await done(); if (gone) throw new Error('the context is lost');
        const px = new Uint8Array(w.w * w.h * 4); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, b.pbo); gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, px); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null); b.bytes ??= new ArrayBuffer(size);
        if (w.bright) repack(Float32Array.from(px, fromByte), w.w, w.h, w.row, w.format, b.bytes); else { const o = new Uint8Array(b.bytes); for (let y = 0; y < w.h; y++) o.set(px.subarray(y * w.w * 4, (y + 1) * w.w * 4), y * w.row); }
      },
      getMappedRange: () => b.bytes!, unmap() { /* the same memory next time */ },
    };
    if (usage & READ) return b;
    if (usage & STORAGE && !(usage & (VERTEX | INDEX | UNIFORM))) {
      const each = whole ? 4 : 16; b.rows = Math.ceil(size / each / TABLE_WIDTH); b.table = Array.from({ length: stream ? RING : 1 }, () => { const t = gl.createTexture()!; texture(WORK, gl.TEXTURE_2D, t); select(WORK); gl.texStorage2D(gl.TEXTURE_2D, 1, whole ? gl.R32UI : gl.RGBA32F, TABLE_WIDTH, b.rows); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST); return t; });
      memory.textures += b.rows * TABLE_WIDTH * each * b.table.length; return b;
    }
    b.gl = gl.createBuffer(); reach(b); gl.bufferData(b.target, size, stream ? gl.DYNAMIC_DRAW : gl.STATIC_DRAW); memory.buffers += size; return b;
  }
  function writeBuffer(b: Buf, at: number, from: ArrayBuffer | ArrayBufferView, offset = 0, bytes?: number): void {
    const own = ArrayBuffer.isView(from), start = (own ? from.byteOffset : 0) + offset * (own ? (from as Uint8Array).BYTES_PER_ELEMENT ?? 1 : 1), n = own ? (bytes === undefined ? from.byteLength - (start - from.byteOffset) : bytes * ((from as Uint8Array).BYTES_PER_ELEMENT ?? 1)) : bytes ?? (from as ArrayBuffer).byteLength - offset, data = own ? from.buffer as ArrayBuffer : from as ArrayBuffer; if (!n) return;
    if (!b.table) { reach(b); gl.bufferSubData(b.target, at, bytesOf(data), start, n); return; }
    if (b.stream && at === 0) { b.now = (b.now + 1) % b.table.length; stale = true; }                    // the ones before may still be read
    const each = b.whole ? 1 : 4, px = b.whole ? wholeOf(data) : floatsOf(data); let texel = at / 4 / each, left = Math.ceil(n / 4 / each), f = start / 4; reading(b);
    // what stands behind the end of a table that begins anew is of no use to anybody, so its last row can be sent as a whole one: then there is one call for all rows
    const full = Math.ceil(left / TABLE_WIDTH) * TABLE_WIDTH; if (b.stream && at === 0 && left > TABLE_WIDTH && f + full * each <= px.length) left = full;
    while (left > 0) { const x = texel % TABLE_WIDTH, y = (texel - x) / TABLE_WIDTH, rows = x || left < TABLE_WIDTH ? 1 : Math.floor(left / TABLE_WIDTH), w = rows > 1 || (!x && left >= TABLE_WIDTH) ? TABLE_WIDTH : Math.min(left, TABLE_WIDTH - x); send(b, x, y, w, rows, px, f); texel += w * rows; left -= w * rows; f += w * rows * each; }
  }
  /** Brings the texture of a table to the unit where shaders read it, and works on it there: so it does not have to be bound a second time. */
  const reading = (b: Buf) => { const u = b.unit < 0 ? WORK : b.unit; texture(u, gl.TEXTURE_2D, b.table![b.now]); select(u); };
  const send = (b: Buf, x: number, y: number, w: number, h: number, px: Float32Array | Uint32Array, from: number) => { if (b.whole) gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, w, h, gl.RED_INTEGER, gl.UNSIGNED_INT, px, from); else gl.texSubImage2D(gl.TEXTURE_2D, 0, x, y, w, h, gl.RGBA, gl.FLOAT, px, from); };
  /** The same memory seen as bytes, floats or whole numbers, made once for each piece of it. */
  const views = new WeakMap<ArrayBuffer, [Uint8Array, Float32Array | null, Uint32Array | null]>(), seen = (b: ArrayBuffer) => { let v = views.get(b); if (!v) views.set(b, v = [new Uint8Array(b), null, null]); return v; }, bytesOf = (b: ArrayBuffer) => seen(b)[0], floatsOf = (b: ArrayBuffer) => { const v = seen(b); return v[1] ??= new Float32Array(b, 0, b.byteLength >> 2); }, wholeOf = (b: ArrayBuffer) => { const v = seen(b); return v[2] ??= new Uint32Array(b, 0, b.byteLength >> 2); };

  /* ---------- textures ---------- */
  const sizeOf = (s: GPUExtent3DStrict): [number, number, number] => (Array.isArray(s) ? [s[0], s[1] ?? 1, s[2] ?? 1] : [(s as GPUExtent3DDict).width, (s as GPUExtent3DDict).height ?? 1, (s as GPUExtent3DDict).depthOrArrayLayers ?? 1]);
  function createTexture({ label = '', size, format, usage, mipLevelCount: mips = 1, sampleCount = 1 }: GPUTextureDescriptor): Tex {
    const [w, h, n] = sizeOf(size as GPUExtent3DStrict), [internal, , , each] = how(format), kind = n > 1 ? gl.TEXTURE_2D_ARRAY : gl.TEXTURE_2D, seen = usage & 16 && !(usage & 2) ? 'targets' : 'textures'; let bytes = 0; for (let m = 0; m < mips; m++) bytes += Math.max(1, w >> m) * Math.max(1, h >> m) * n * each * sampleCount;
    const t: Tex = {
      label, width: w, height: h, depthOrArrayLayers: n, mipLevelCount: mips, format, sampleCount, gl: null, rb: null, target: kind, whole: null, frames: [], bytes,
      createView(d) {
        if (!d || (d.baseMipLevel === undefined && d.baseArrayLayer === undefined && d.mipLevelCount === undefined)) return t.whole ??= { tex: t, mip: 0, mips, layer: 0, fbos: null, screen: false };
        const mip = d.baseMipLevel ?? 0; return { tex: t, mip, mips: d.mipLevelCount ?? mips - mip, layer: d.baseArrayLayer ?? 0, fbos: null, screen: false };
      },
      destroy() { if (!t.bytes) return; memory[seen] -= t.bytes; t.bytes = 0; for (const f of t.frames) { if (frame === f) frame = undefined; gl.deleteFramebuffer(f); } if (t.rb) gl.deleteRenderbuffer(t.rb); if (t.gl) { for (const list of [flat, deep]) list.forEach((x, i) => { if (x === t.gl) list[i] = null; }); gl.deleteTexture(t.gl); } },
    };
    memory[seen] += bytes;
    t.kept = (arguments[0] as { kept?: boolean }).kept;
    if (sampleCount > 1) { t.rb = gl.createRenderbuffer(); gl.bindRenderbuffer(gl.RENDERBUFFER, t.rb); gl.renderbufferStorageMultisample(gl.RENDERBUFFER, sampleCount, internal, w, h); return t; }
    t.gl = gl.createTexture(); work(t); if (n > 1) gl.texStorage3D(kind, mips, internal, w, h, n); else gl.texStorage2D(kind, mips, internal, w, h);
    gl.texParameteri(kind, gl.TEXTURE_MIN_FILTER, mips > 1 ? gl.NEAREST_MIPMAP_NEAREST : gl.NEAREST); gl.texParameteri(kind, gl.TEXTURE_MAG_FILTER, gl.NEAREST); gl.texParameteri(kind, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(kind, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE); return t;
  }
  const originOf = (o?: GPUOrigin3D): [number, number, number] => { const a = (o ?? []) as number[]; return [a[0] ?? 0, a[1] ?? 0, a[2] ?? 0]; };
  function writeTexture(to: GPUTexelCopyTextureInfo, from: ArrayBuffer | ArrayBufferView, l: GPUTexelCopyBufferLayout, size: GPUExtent3DStrict): void {
    const t = to.texture as unknown as Tex, [w, h] = sizeOf(size), [x, y, z] = originOf(to.origin), [, format, type, each] = how(t.format), start = (ArrayBuffer.isView(from) ? from.byteOffset : 0) + (l.offset ?? 0), buf = (ArrayBuffer.isView(from) ? from.buffer : from) as ArrayBuffer, n = Math.min(buf.byteLength - start, (l.bytesPerRow ?? w * each) * h);
    const px = type === gl.HALF_FLOAT || type === gl.UNSIGNED_SHORT ? new Uint16Array(buf, start, n >> 1) : type === gl.FLOAT ? new Float32Array(buf, start, n >> 2) : new Uint8Array(buf, start, n), row = (l.bytesPerRow ?? w * each) / each; work(t);
    if (row !== w) gl.pixelStorei(gl.UNPACK_ROW_LENGTH, row); if (t.target === gl.TEXTURE_2D) gl.texSubImage2D(t.target, to.mipLevel ?? 0, x, y, w, h, format, type, px); else gl.texSubImage3D(t.target, to.mipLevel ?? 0, x, y, z, w, h, 1, format, type, px); if (row !== w) gl.pixelStorei(gl.UNPACK_ROW_LENGTH, 0);
  }
  function copyExternalImageToTexture(from: GPUCopyExternalImageSourceInfo, to: GPUCopyExternalImageDestInfo, size: GPUExtent3DStrict): void {
    const t = to.texture as unknown as Tex, [w, h] = sizeOf(size), [x, y, z] = originOf(to.origin), [, format, type] = how(t.format), im = from.source as ImageBitmap; work(t);
    if (t.target === gl.TEXTURE_2D) gl.texSubImage2D(t.target, to.mipLevel ?? 0, x, y, w, h, format, type, im); else gl.texSubImage3D(t.target, to.mipLevel ?? 0, x, y, z, w, h, 1, format, type, im);
  }
  const FILTER = { nearest: { nearest: gl.NEAREST_MIPMAP_NEAREST, linear: gl.NEAREST_MIPMAP_LINEAR }, linear: { nearest: gl.LINEAR_MIPMAP_NEAREST, linear: gl.LINEAR_MIPMAP_LINEAR } } as const, WRAP = { repeat: gl.REPEAT, 'mirror-repeat': gl.MIRRORED_REPEAT, 'clamp-to-edge': gl.CLAMP_TO_EDGE } as Record<string, number>;
  function createSampler(d: GPUSamplerDescriptor = {}): Samp {
    const s = gl.createSampler()!, set = (k: number, v: number) => gl.samplerParameteri(s, k, v); set(gl.TEXTURE_MIN_FILTER, d.compare ? gl[d.minFilter === 'linear' ? 'LINEAR' : 'NEAREST'] : FILTER[d.minFilter ?? 'nearest'][d.mipmapFilter ?? 'nearest']); set(gl.TEXTURE_MAG_FILTER, d.magFilter === 'linear' ? gl.LINEAR : gl.NEAREST);
    set(gl.TEXTURE_WRAP_S, WRAP[d.addressModeU ?? 'clamp-to-edge']); set(gl.TEXTURE_WRAP_T, WRAP[d.addressModeV ?? 'clamp-to-edge']); if (d.compare) { set(gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE); set(gl.TEXTURE_COMPARE_FUNC, COMPARE[d.compare]); }
    if (aniso && (d.maxAnisotropy ?? 1) > 1) gl.samplerParameterf(s, aniso.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(d.maxAnisotropy!, most)); return { sampler: s };
  }

  /* ---------- groups ---------- */
  function createBindGroup({ entries }: { entries: Iterable<{ binding: number; resource: { buffer?: Buf; offset?: number; size?: number } | Buf | Tex | View | Samp }> }): Group {
    const by: (Slot | undefined)[] = [];
    for (const e of entries) {
      const r = e.resource as Partial<Buf & Tex & View & Samp & { buffer: Buf; offset: number }>, s: Slot = { k: 0, at: e.binding, buf: null, offset: 0, bytes: 0, view: null, samp: null };
      if (r.sampler) { s.k = 3; s.samp = r.sampler; } else if (r.buffer) { s.buf = r.buffer; s.k = r.buffer.table ? 2 : 0; s.offset = r.offset ?? 0; s.bytes = (r as { size?: number }).size ?? r.buffer.size; } else if (r.tex) { s.k = 1; s.view = r as View; } else if (r.createView) { s.k = 1; s.view = r.createView(); } else throw new Error('what is this to bind?');
      by[e.binding] = s;
    }
    return { by };
  }

  /* ---------- pipelines ---------- */
  const COMPARE: Record<string, number> = { never: gl.NEVER, less: gl.LESS, equal: gl.EQUAL, 'less-equal': gl.LEQUAL, greater: gl.GREATER, 'not-equal': gl.NOTEQUAL, 'greater-equal': gl.GEQUAL, always: gl.ALWAYS };
  const BLEND: Record<string, number> = { zero: gl.ZERO, one: gl.ONE, src: gl.SRC_COLOR, 'one-minus-src': gl.ONE_MINUS_SRC_COLOR, 'src-alpha': gl.SRC_ALPHA, 'one-minus-src-alpha': gl.ONE_MINUS_SRC_ALPHA, dst: gl.DST_COLOR, 'one-minus-dst': gl.ONE_MINUS_DST_COLOR, 'dst-alpha': gl.DST_ALPHA, 'one-minus-dst-alpha': gl.ONE_MINUS_DST_ALPHA };
  const VERTICES: Record<string, [n: number, type: number, norm: boolean, int: boolean]> = {
    float32x2: [2, gl.FLOAT, false, false], float32x3: [3, gl.FLOAT, false, false], float32x4: [4, gl.FLOAT, false, false], snorm16x2: [2, gl.SHORT, true, false], snorm16x4: [4, gl.SHORT, true, false], unorm8x4: [4, gl.UNSIGNED_BYTE, true, false],
    'unorm10-10-10-2': [4, gl.UNSIGNED_INT_2_10_10_10_REV, true, false], uint8x4: [4, gl.UNSIGNED_BYTE, false, true], uint32: [1, gl.UNSIGNED_INT, false, true],
  };
  interface Module { id: number; label: string; shader: number; stages: Map<string, { stage: Stage; gl: WebGLShader }>; getCompilationInfo(): Promise<{ messages: { type: string; message: string; lineNum: number }[] }> }
  let modules = 0; const layouts = new Map<string, Arrays>(), programs = new Map<string, Program>(); let empty: WebGLShader | null = null;
  function createShaderModule({ label = '', code }: GPUShaderModuleDescriptor): Module {
    if (!naga) throw new Error('the translator is not there yet'); let shader = 0, messages: { type: string; message: string; lineNum: number }[] = [];
    try { shader = naga.read(code); } catch (e) { messages = [{ type: 'error', message: String((e as Error).message), lineNum: Number(/^line (\d+)/.exec((e as Error).message)?.[1] ?? 1) }]; }
    return { id: ++modules, label, shader, stages: new Map(), getCompilationInfo: async () => ({ messages }) };
  }
  function compile(kind: number, code: string): WebGLShader { const s = gl.createShader(kind)!; gl.shaderSource(s, code); gl.compileShader(s); return s; }
  function stageOf(m: Module, vertex: boolean, entry: string, constants: Record<string, number> | undefined, upright: boolean): { stage: Stage; gl: WebGLShader; key: string } {
    const key = `${m.id} ${entry} ${vertex && upright} ${constants ? JSON.stringify(constants) : ''}`; let s = m.stages.get(key);
    if (!s) try { const stage = naga!.stage(m.shader, vertex, entry, constants); s = { stage, gl: compile(vertex ? gl.VERTEX_SHADER : gl.FRAGMENT_SHADER, finishGl(stage, vertex, upright, !!clip)) }; m.stages.set(key, s); } catch (e) { throw new Error(`WebGL: ${m.label}: ${(e as Error).message}`); }
    return { ...s, key };
  }
  function createRenderPipeline(d: GPURenderPipelineDescriptor): Pipe {
    const v = d.vertex, f = d.fragment, z = d.depthStencil, to = [...(f?.targets ?? [])][0], screen = to?.format === 'bgra8unorm', buffers = [...(v.buffers ?? [])] as GPUVertexBufferLayout[], id = JSON.stringify(buffers); let a = layouts.get(id);
    if (!a) { layouts.set(id, a = { slots: buffers.map(b => ({ stride: b.arrayStride, each: b.stepMode === 'instance' ? 1 : 0, attrs: [...b.attributes].map(x => { const k = VERTICES[x.format]; if (!k) throw new Error(`no vertices of ${x.format} in WebGL mode`); return { loc: x.shaderLocation, n: k[0], type: k[1], norm: k[2], int: k[3], at: x.offset }; }) })), many: buffers.some(b => b.stepMode === 'instance'), made: [], last: null }); all.add(a); }
    const vs = stageOf(v.module as unknown as Module, true, v.entryPoint!, v.constants as Record<string, number>, screen), fs = f ? stageOf(f.module as unknown as Module, false, f.entryPoint!, f.constants as Record<string, number>, false) : null, none = fs ? null : empty ??= compile(gl.FRAGMENT_SHADER, '#version 300 es\nprecision mediump float;\nvoid main() {}'), key = `${vs.key}|${fs?.key ?? ''}`;
    let own = programs.get(key); if (!own) { own = { gl: gl.createProgram()!, vs: vs.gl, fs: fs?.gl ?? none!, stages: [vs.stage, fs?.stage ?? null], works: null, why: '', images: [], uses: [[], [], [], []], layouts: [0, 1, 2, 3].map(i => (d.layout as unknown as { bindGroupLayouts?: unknown[] } | undefined)?.bindGroupLayouts?.[i] ?? {}), seated: false, first: null, from: 0 }; gl.attachShader(own.gl, own.vs); gl.attachShader(own.gl, own.fs); gl.linkProgram(own.gl); programs.set(key, own); }
    const b = to?.blend, p: Pipe = {
      label: d.label ?? '', own, arrays: a, mode: d.primitive?.topology === 'triangle-strip' ? gl.TRIANGLE_STRIP : gl.TRIANGLES, test: z ? COMPARE[z.depthCompare ?? 'always'] : 0, mask: z?.depthWriteEnabled ?? false, cull: d.primitive?.cullMode === 'back', ccw: d.primitive?.frontFace !== 'cw', bias: z?.depthBias ?? 0, slope: z?.depthBiasSlopeScale ?? 0,
      blend: b ? [BLEND[b.color.srcFactor ?? 'one'], BLEND[b.color.dstFactor ?? 'zero'], BLEND[b.alpha.srcFactor ?? 'one'], BLEND[b.alpha.dstFactor ?? 'zero']] : null, colour: to ? to.writeMask ?? 15 : 0, cover: d.multisample?.alphaToCoverageEnabled ?? false,
    };
    if (d.multisample?.count) p.into = 'picture'; else if (z && !to) p.into = 'shadow';
    opening.push(p); return p;
  }
  /** Units and slots that the things of a layout have already, by their numbers. */
  const homes = new WeakMap<object, Map<string, number>>(), homeOf = (o: Program, set: number) => { const l = o.layouts[set] as object; let h = homes.get(l); if (!h) homes.set(l, h = new Map()); return h; }; let slots = 0;
  /** Asks a linked program where everything is. The first question waits for the compiler. */
  function ask(o: Program, label: string): void {
    if (!gl.getProgramParameter(o.gl, gl.LINK_STATUS)) { o.works = false; if (gone || gl.isContextLost()) return; o.why = [gl.getShaderInfoLog(o.vs), gl.getShaderInfoLog(o.fs), gl.getProgramInfoLog(o.gl)].filter(Boolean).join('\n').slice(0, 1500) || 'did not link'; onError(`WebGL: ${label}: ${o.why}`, false); return; }
    const was = program, /** Which block of this program lies in a slot: there are more of them in the game than slots, but never two of a program in one. */ mine = new Map<number, string>(); if (program !== o.gl) gl.useProgram(program = o.gl);
    for (const s of o.stages.splice(0)) { if (!s) continue;
      for (const b of s.blocks) { const i = gl.getUniformBlockIndex(o.gl, b.name); if (i === gl.INVALID_INDEX) continue; const home = homeOf(o, b.group), key = `u${b.binding}`, who = `${b.group} ${b.binding}`; let to = home.get(key); if (to === undefined || (mine.get(to) ?? who) !== who) { do to = slots++ % SLOTS; while (mine.has(to)); home.set(key, to); } mine.set(to, who); gl.uniformBlockBinding(o.gl, i, to); if (!o.uses[b.group].some(x => x.at === b.binding)) o.uses[b.group].push({ at: b.binding, to }); }
      for (const m of s.images) { const where = gl.getUniformLocation(o.gl, m.name); if (!where) continue; const had = o.images.find(x => x.set === m.group && x.use.at === m.binding); if (had) { had.where.push(where); if (had.group < 0) { had.group = m.sg; had.sb = m.sb; } } else { const use = { at: m.binding, to: -1 }; o.images.push({ set: m.group, use, where: [where], group: m.sg, sb: m.sb, like: new RegExp(`(\\w+) ${m.name};`).exec(s.code)?.[1] }); o.uses[m.group].push(use); } }
      if (s.first) o.first = gl.getUniformLocation(o.gl, 'naga_vs_first_instance');
    }
    if (was && was !== o.gl) gl.useProgram(program = was); o.works = true;
  }
  const works = ({ own, label }: Pipe): boolean => { if (own.works === null) ask(own, label); return own.works === true; };
  const pause = (ms: number) => new Promise<void>(ok => setTimeout(ok, ms)), compiled = ({ own }: Pipe) => own.works !== null || !beside || gone || !!gl.getProgramParameter(own.gl, beside.COMPLETION_STATUS_KHR);
  async function createRenderPipelineAsync(d: GPURenderPipelineDescriptor): Promise<Pipe> { await pause(0); const p = createRenderPipeline(d); while (!compiled(p)) await pause(16); if (!works(p)) throw new Error(`WebGL: ${p.label}: ${p.own.why || 'the context is lost'}`); rehearse(p); return p; }

  /* ---------- drawing ---------- */
  let pipe: Pipe | null = null, live: Pipe | null = null, stale = true, blending: number[] | null = null, blendOn = false, testOn = false, test = 0, maskOn = true, cullOn = false, face = 0, biasOn = false, bias = 0, slope = 0, colour = 15, coverOn = false, ib: Buf | null = null, ibType = 0, ibSize = 4;
  const wanted: (Group | null)[] = [null, null, null, null], bound: (Group | null)[] = [null, null, null, null], vb: (Buf | null)[] = [null, null], vbAt = [0, 0], turn = (cap: number, now: boolean, on: boolean) => { if (now !== on) { if (on) gl.enable(cap); else gl.disable(cap); } return on; };
  function settle(p: Pipe): void {
    if (p.own.gl !== program) gl.useProgram(program = p.own.gl);
    testOn = turn(gl.DEPTH_TEST, testOn, p.test !== 0); if (p.test) { if (test !== p.test) gl.depthFunc(test = p.test); if (maskOn !== p.mask) gl.depthMask(maskOn = p.mask); }
    cullOn = turn(gl.CULL_FACE, cullOn, p.cull); const f = p.ccw === upside ? gl.CW : gl.CCW; if (face !== f) gl.frontFace(face = f);
    biasOn = turn(gl.POLYGON_OFFSET_FILL, biasOn, p.bias !== 0 || p.slope !== 0); if (biasOn && (bias !== p.bias || slope !== p.slope)) gl.polygonOffset(slope = p.slope, bias = p.bias);
    blendOn = turn(gl.BLEND, blendOn, p.blend !== null); if (p.blend && p.blend !== blending) { const [a, b, c, d] = p.blend; if (!blending || blending[0] !== a || blending[1] !== b || blending[2] !== c || blending[3] !== d) gl.blendFuncSeparate(a, b, c, d); blending = p.blend; }
    if (colour !== p.colour) { colour = p.colour; gl.colorMask(!!(colour & 1), !!(colour & 2), !!(colour & 4), !!(colour & 8)); } coverOn = turn(gl.SAMPLE_ALPHA_TO_COVERAGE, coverOn, p.cover);
  }
  /** Finds a unit for every texture of a program that is about to draw for the first time. Pictures of the same layout and number have the same one in all programs, because they change together. Otherwise it is the one where the
   *  same picture is read by the same sampler already, or one that is free. When none is left, two have to share the one that nobody has asked for the longest: whatever only helped to load, and then what is bound once in a picture. */
  const asked = new Float64Array(SEATS); let pictures = 1;
  function seat(o: Program): void {
    const taken = new Set<number>(); o.seated = true;
    for (const m of o.images) {
      const s = wanted[m.set]!.by[m.use.at]!, raw = s.view ? s.view.tex.gl : s.buf!.table![s.buf!.now], how = m.group < 0 ? null : wanted[m.group]!.by[m.sb]!.samp, home = homeOf(o, m.set), key = `${how ? 's' : 't'}${m.use.at}`; let u = home.get(key) ?? -1;
      if (u < 0 || taken.has(u)) {
        u = -1; for (let k = 0; k < WORK && u < 0; k++) if (!taken.has(k) && samplers[k] === how && (flat[k] === raw || deep[k] === raw)) u = k;
        if (u < 0) for (let k = 0; k < WORK; k++) if (!taken.has(k) && (u < 0 || asked[k] < asked[u])) u = k; home.set(key, u);
      }
      taken.add(u); asked[u] = pictures; m.use.to = u; for (const w of m.where) gl.uniform1i(w, u);
    }
  }
  /** Begins at the end where the last unit was: when one set of pictures follows on another, that saves a call each time. */
  function bindGroup(g: Group, uses: readonly Use[]): void {
    const n = uses.length, back = n > 1 && uses[n - 1].to === unit; for (let i = 0; i < n; i++) {
      const { at, to } = uses[back ? n - 1 - i : i], s = g.by[at]!;
      if (s.k) asked[to] = pictures;
      if (s.k === 0) { const b = s.buf!.gl; if (blocks[to] !== b || blockAt[to] !== s.offset) { if (s.offset) gl.bindBufferRange(gl.UNIFORM_BUFFER, to, b, s.offset, s.bytes); else gl.bindBufferBase(gl.UNIFORM_BUFFER, to, b); blocks[to] = b; blockAt[to] = s.offset; } }
      else if (s.k === 1) { const v = s.view!, t = v.tex; if (t === drawn || v.mip) texture(to, gl.TEXTURE_2D, aside(t, v.mip, v.layer).gl); else texture(to, t.target, t.gl); }
      else { const b = s.buf!; b.unit = to; texture(to, gl.TEXTURE_2D, b.table![b.now]); }
    }
  }
  /** `base`: the vertex that counts as the first one. */
  function vertices(a: Arrays, indexed: boolean, base: number): void {
    const n = a.slots.length, x = indexed ? ib : null, b0 = n > 0 ? vb[0] : null, b1 = n > 1 ? vb[1] : null; let v = a.last;
    if (!v || v.b[0] !== b0 || v.b[1] !== b1 || v.ib !== x) {
      v = null; for (const m of a.made) if (m.b[0] === b0 && m.b[1] === b1 && m.ib === x) { v = m; break; }
      if (!v) { v = { vao: gl.createVertexArray()!, b: [b0, b1], ib: x, at: [-1, -1] }; a.made.push(v); vertexArray(v.vao); if (x) gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, x.gl); for (const s of a.slots) for (const t of s.attrs) { gl.enableVertexAttribArray(t.loc); if (s.each) gl.vertexAttribDivisor(t.loc, 1); } }
      a.last = v;
    }
    vertexArray(v.vao);
    for (let i = 0; i < n; i++) { const s = a.slots[i], at = vbAt[i] + (s.each ? 0 : base * s.stride); if (v.at[i] === at) continue; v.at[i] = at; arrays(vb[i]!.gl); for (const t of s.attrs) { if (t.int) gl.vertexAttribIPointer(t.loc, t.n, t.type, s.stride, at + t.at); else gl.vertexAttribPointer(t.loc, t.n, t.type, t.norm, s.stride, at + t.at); } }
  }
  /** Brings everything the next draw needs into the context; false if its program does not work. */
  function ready(indexed: boolean, first: number, base: number): boolean {
    const p = pipe!, o = p.own; if (p !== live && !works(p)) return false; let fresh = stale, other = stale; stale = false; if (p !== live) { settle(p); live = p; fresh = other = true; if (!o.seated) seat(o); }
    for (let i = 0; i < 4; i++) { const g = wanted[i]; if (g && (fresh || g !== bound[i])) { bindGroup(g, o.uses[i]); if (i < 2 && g !== bound[i]) other = true; bound[i] = g; } }                 // samplers lie in the first two groups only
    if (other) for (const m of o.images) sampler(m.use.to, m.group < 0 ? null : wanted[m.group]!.by[m.sb]!.samp);
    if (o.first && o.from !== first) gl.uniform1ui(o.first, o.from = first); vertices(p.arrays, indexed, base); return true;
  }
  /** Draws all pieces of a batch with what is set: what each of them belongs to, the shader finds out by its corners (gl/pieces.ts), so nothing has to be said between two of them. One call after the other where a browser cannot take
   *  them all at once. */
  function pieces({ n, corners, bytes, times }: Batch): void {
    if (!n || !ready(true, 0, 0)) return; const { mode } = pipe!; if (multi && n > 1) { multi.multiDrawElementsInstancedWEBGL(mode, corners, 0, ibType, bytes, 0, times, 0, n); return; }
    for (let i = 0; i < n; i++) if (times[i] === 1) gl.drawElements(mode, corners[i], ibType, bytes[i]); else gl.drawElementsInstanced(mode, corners[i], ibType, bytes[i], times[i]);
  }
  /** Only this much of the picture is drawn in the open pass, from its first corner (lite.ts). The rest is neither cleared nor kept nor copied: the scissor stands before the pass clears, because chips that draw in tiles then leave the others alone,
   *  and the samples are put together while the tiles are still at hand only if exactly that rectangle is copied. */
  let part: readonly [number, number] | null = null; const BOTH = [gl.COLOR_ATTACHMENT0, gl.DEPTH_ATTACHMENT];
  const DEPTH_ONLY = [gl.DEPTH_ATTACHMENT], COLOUR_ONLY = [gl.COLOR_ATTACHMENT0]; let upside = true, /** What the pass draws into. */ drawn: Tex | null = null, open: { into: View | null; depth: boolean; keep: boolean } | null = null;
  const pass = {
    setPipeline(p: Pipe) { pipe = p; }, setBindGroup(i: number, g: Group) { wanted[i] = g; }, setVertexBuffer(i: number, b: Buf, at = 0) { vb[i] = b; vbAt[i] = at; }, setIndexBuffer(b: Buf, f: string) { ib = b; ibType = f === 'uint16' ? gl.UNSIGNED_SHORT : gl.UNSIGNED_INT; ibSize = f === 'uint16' ? 2 : 4; },
    setViewport(x: number, y: number, w: number, h: number) { gl.viewport(x, y, w, h); },
    setScissorRect() { /* done when the pass began, see `part` */ },
    draw(n: number, many = 1, first = 0, from = 0) { if (n && many && ready(false, from, 0)) { if (many === 1 && !pipe!.arrays.many) gl.drawArrays(pipe!.mode, first, n); else gl.drawArraysInstanced(pipe!.mode, first, n, many); } },
    drawIndexed(n: number, many = 1, first = 0, base = 0, from = 0) { if (n && many && ready(true, from, base)) { if (many === 1 && !pipe!.arrays.many) gl.drawElements(pipe!.mode, n, ibType, first * ibSize); else gl.drawElementsInstanced(pipe!.mode, n, ibType, first * ibSize, many); } },
    /** Not a buffer but the batch itself: whoever stands between the scene and this pass knows the name and hands it on. */ drawIndexedIndirect(b: Batch) { pieces(b); },
    end() {
      if (open?.depth && !open.keep) gl.invalidateFramebuffer(gl.FRAMEBUFFER, DEPTH_ONLY);
      if (open?.into) {                                                                                 // the four samples of every pixel become one
        const from = frame!, t = open.into.tex, to = frameOf(open.into, null); gl.bindFramebuffer(gl.READ_FRAMEBUFFER, from); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, to); frame = undefined;
        const [w, h] = part ?? [t.width, t.height];
        gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.COLOR_BUFFER_BIT, gl.NEAREST); gl.invalidateFramebuffer(gl.READ_FRAMEBUFFER, COLOUR_ONLY);
      } open = null;
      if (part) { gl.disable(gl.SCISSOR_TEST); part = null; }
    },
  };
  const sound = new Set<string>(); function frameOf(v: View, depth: View | null): WebGLFramebuffer {
    const home = v.mips === v.tex.mipLevelCount && v.layer === 0 ? v.tex.createView() : v; home.fbos ??= new Map(); let f = home.fbos.get(depth); if (f) return f; f = gl.createFramebuffer()!; home.fbos.set(depth, f); target(f); if (!brief(v)) v.tex.frames.push(f);
    const put = (at: number, x: View) => { const t = x.tex; if (t.rb) gl.framebufferRenderbuffer(gl.FRAMEBUFFER, at, gl.RENDERBUFFER, t.rb); else if (t.target === gl.TEXTURE_2D) gl.framebufferTexture2D(gl.FRAMEBUFFER, at, gl.TEXTURE_2D, t.gl, x.mip); else gl.framebufferTextureLayer(gl.FRAMEBUFFER, at, t.gl, x.mip, x.layer); }, deepOnly = v.tex.format.startsWith('depth');
    // in the place of the depth there may be a second picture that is drawn at the same time
    if (depth && !depth.tex.format.startsWith('depth')) { put(gl.COLOR_ATTACHMENT1, depth); gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]); depth = null; }
    put(deepOnly ? gl.DEPTH_ATTACHMENT : gl.COLOR_ATTACHMENT0, v); if (depth) put(gl.DEPTH_ATTACHMENT, depth); if (deepOnly) { gl.drawBuffers([gl.NONE]); gl.readBuffer(gl.NONE); }
    // the question is asked once for each kind of frame: the page has to wait for the answer, and somebody may be riding
    const kind = `${v.tex.format} ${v.tex.sampleCount} ${v.tex.target} ${depth?.tex.format}`; if (sound.has(kind)) return f; sound.add(kind);
    const s = gl.checkFramebufferStatus(gl.FRAMEBUFFER); if (s !== gl.FRAMEBUFFER_COMPLETE && !gl.isContextLost()) onError(`WebGL cannot draw into ${v.tex.label} (${v.tex.format}, 0x${s.toString(16)})`, false); return f;
  }
  /** Levels of a picture are drawn into once, while it is made. */
  const once: View[] = [], brief = (v: View) => v.tex.mipLevelCount > 1 && !v.tex.kept, NOTHING = [0, 0, 0, 0], /** What a pass is cleared with. */ ink = new Float64Array(4); let depth = 1;
  function beginRenderPass(d: GPURenderPassDescriptor): typeof pass {
    const c = [...d.colorAttachments][0] as unknown as { view: View; resolveTarget?: View; loadOp: string; clearValue?: number[] } | undefined, z = d.depthStencilAttachment as unknown as { view: View; depthClearValue: number; depthLoadOp: string; depthStoreOp: string } | undefined, v = c?.view ?? z!.view, t = v.tex, w = v.screen ? canvas.width : Math.max(1, t.width >> v.mip), h = v.screen ? canvas.height : Math.max(1, t.height >> v.mip);
    const second = ([...d.colorAttachments][1] as unknown as { view: View } | undefined)?.view ?? null;
    target(v.screen ? null : frameOf(v, c && z ? z.view : second)); if (!v.screen && brief(v)) once.push(v); upside = !v.screen; drawn = v.screen ? null : t; gl.viewport(0, 0, w, h); let bits = 0;
    if ((part = (d as { part?: readonly [number, number] }).part ?? null)) { gl.invalidateFramebuffer(gl.FRAMEBUFFER, z ? BOTH : COLOUR_ONLY); gl.viewport(0, 0, part[0], part[1]); gl.enable(gl.SCISSOR_TEST); gl.scissor(0, 0, part[0], part[1]); }
    if (c?.loadOp === 'clear') { const [a, b, e, f] = c.clearValue ?? NOTHING; if (ink[0] !== a || ink[1] !== b || ink[2] !== e || ink[3] !== f) { gl.clearColor(a, b, e, f); ink[0] = a; ink[1] = b; ink[2] = e; ink[3] = f; } bits |= gl.COLOR_BUFFER_BIT; if (colour !== 15) { gl.colorMask(true, true, true, true); colour = 15; } } if (z?.depthLoadOp === 'clear') { if (depth !== z.depthClearValue) gl.clearDepth(depth = z.depthClearValue); bits |= gl.DEPTH_BUFFER_BIT; if (!maskOn) gl.depthMask(maskOn = true); }
    if (bits) gl.clear(bits); open = { into: c?.resolveTarget ?? null, depth: !!z, keep: z?.depthStoreOp === 'store' }; pipe = live = null; stale = true; wanted.fill(null); return pass;
  }

  /** Many drivers finish a program only when something is drawn with it, and for the very kind of picture, corners and blending it is drawn with. That takes longer than a picture may, and the first slide or the first puff
   *  of dust held up the ride for it. So whatever draws into the picture or a shadow map does it once beforehand, unseen: a triangle without size, out of buffers full of zeros. */
  let stage_: { frames: Record<'picture' | 'shadow', WebGLFramebuffer>; block: Buf; corners: Buf; like: Record<string, { t: Tex; s: Samp | null }> } | null = null;
  function rehearse(p: Pipe): void {
    if (!p.into || !p.own.works || gone) return; const tex = (format: GPUTextureFormat, n = 1, sampleCount = 1) => createTexture({ label: 'rehearsal', size: [4, 4, n], format, sampleCount, usage: 16 });
    if (!stage_) { const shade = tex('depth32float', 2); stage_ = { frames: { picture: frameOf(tex('rgba8unorm', 1, 4).createView(), tex('depth32float', 1, 4).createView()), shadow: frameOf(shade.createView({ baseArrayLayer: 1, arrayLayerCount: 1 }), null) }, block: createBuffer({ size: 16384, usage: UNIFORM }), corners: createBuffer({ size: 1024, usage: VERTEX }),
      like: { sampler2D: { t: tex('rgba8unorm'), s: null }, sampler2DArray: { t: tex('rgba8unorm', 2), s: null }, usampler2D: { t: tex('r16uint'), s: null }, sampler2DArrayShadow: { t: tex('depth32float', 2), s: createSampler({ compare: 'less' }) } } }; }
    const { frames, block, corners, like } = stage_, was = [vb[0], vb[1], vbAt[0], vbAt[1]] as const; target(frames[p.into]); gl.viewport(0, 0, 4, 4); settle(p); for (let i = 0; i < SLOTS; i++) if (blocks[i] !== block.gl || blockAt[i]) { gl.bindBufferBase(gl.UNIFORM_BUFFER, i, block.gl); blocks[i] = block.gl; blockAt[i] = 0; }
    // whatever has not drawn yet has no units of its own (`seat`), so it gets the first ones for this once: two kinds of sampler in one unit are refused
    for (const [i, m] of p.own.images.entries()) { const l = like[m.like ?? ''] ?? like.sampler2D, u = p.own.seated ? m.use.to : i; if (!p.own.seated) for (const w of m.where) gl.uniform1i(w, u); texture(u, l.t.target, l.t.gl); sampler(u, l.s?.sampler ?? null); } vb[0] = vb[1] = corners; vbAt[0] = vbAt[1] = 0; vertices(p.arrays, false, 0); gl.drawArraysInstanced(p.mode, 0, 3, 1); [vb[0], vb[1], vbAt[0], vbAt[1]] = was; live = null; stale = true; bound.fill(null);
  }

  /* ---------- copies, and waiting for the card ---------- */
  const side = { read: null as WebGLFramebuffer | null };
  /** Whatever can be read as a frame: a level and layer of a texture. Nothing stays in that frame: a texture that is deleted while it hangs there lives on, the next one often gets its number, and then a driver that
   *  looks only at the number goes on reading the old one. That was seen on Android 14. */
  function readFrom(t: Tex, mip: number, layer: number, take: () => void): void {
    side.read ??= gl.createFramebuffer()!; gl.bindFramebuffer(gl.READ_FRAMEBUFFER, side.read); frame = undefined; if (t.target === gl.TEXTURE_2D) gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t.gl, mip); else gl.framebufferTextureLayer(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, t.gl, mip, layer);
    take(); gl.framebufferTexture2D(gl.READ_FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, null, 0);
  }
  /** One level of a picture to read from, as a texture of its own. WebGL 2 could show it in place, but phones cannot be trusted with that. A smaller level is drawn from the larger one before it, and Android's
   *  web view (seen with Chromium 113) refuses every draw that reads the texture it draws into, whatever the level: no smaller levels, and everything far away is black. And the first level that is to be seen
   *  (TEXTURE_BASE_LEVEL) means nothing to texelFetch on some drivers: seen on Android 14, where each smaller level was packed out of a corner of the largest one, and far trees became solid boxes.
   *  So the level is copied, and a view that begins with the largest level shows all of them. There is one copy of each size, good until the next one is asked for; they are given back when nothing has been made for a while. */
  const asides = new Map<string, Tex>(); let tidy: ReturnType<typeof setTimeout> | undefined;
  function aside(t: Tex, mip: number, layer: number): Tex {
    const w = Math.max(1, t.width >> mip), h = Math.max(1, t.height >> mip), key = `${t.format} ${w} ${h}`, was = frame; let c = asides.get(key); if (!c) asides.set(key, c = createTexture({ label: 'aside', size: [w, h], format: t.format, usage: 2 }));
    readFrom(t, mip, layer, () => { work(c); gl.copyTexSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 0, 0, w, h); }); if (was !== undefined) gl.bindFramebuffer(gl.READ_FRAMEBUFFER, frame = was);
    clearTimeout(tidy); tidy = setTimeout(() => { for (const x of asides.values()) x.destroy(); asides.clear(); }, 3000); return c;
  }
  let small: Tex | null = null, squeeze: Pipe | null = null;
  function squeezed(t: Tex, w: number, h: number): Tex {
    if (!squeeze) { const own = program = gl.createProgram()!; for (const [k, c] of [[gl.VERTEX_SHADER, CORNERS], [gl.FRAGMENT_SHADER, SQUEEZE]] as const) gl.attachShader(own, compile(k, c)); gl.linkProgram(own); gl.useProgram(own); gl.uniform1i(gl.getUniformLocation(own, 't'), WORK); squeeze = { own: { gl: own }, test: 0, mask: false, cull: false, ccw: true, bias: 0, slope: 0, blend: null, colour: 15, cover: false } as Pipe; }
    if (small?.width !== w || small.height !== h) { small?.destroy(); small = createTexture({ label: 'squeezed', size: [w, h], format: 'rgba8unorm', usage: 16 }); }
    target(frameOf(small.createView(), null)); gl.viewport(0, 0, w, h); settle(squeeze); vertexArray(null); work(t); sampler(WORK, null); gl.drawArrays(gl.TRIANGLES, 0, 3); live = null; stale = true; return small;
  }
  const encoder = {
    beginRenderPass, finish: () => encoder,
    beginComputePass() { throw new Error('there is no compute in WebGL mode'); },
    copyBufferToBuffer(a: Buf, at: number, b: Buf, to: number, n: number) { gl.bindBuffer(gl.COPY_READ_BUFFER, a.gl); gl.bindBuffer(gl.COPY_WRITE_BUFFER, b.gl); gl.copyBufferSubData(gl.COPY_READ_BUFFER, gl.COPY_WRITE_BUFFER, at, to, n); },
    copyTextureToTexture(a: GPUTexelCopyTextureInfo, b: GPUTexelCopyTextureInfo, size: GPUExtent3DStrict) {
      const [w, h] = sizeOf(size), from = originOf(a.origin), to = originOf(b.origin), t = b.texture as unknown as Tex;
      readFrom(a.texture as unknown as Tex, a.mipLevel ?? 0, from[2], () => { work(t); if (t.target === gl.TEXTURE_2D) gl.copyTexSubImage2D(t.target, b.mipLevel ?? 0, to[0], to[1], from[0], from[1], w, h); else gl.copyTexSubImage3D(t.target, b.mipLevel ?? 0, to[0], to[1], to[2], from[0], from[1], w, h); });
    },
    copyTextureToBuffer(a: GPUTexelCopyTextureInfo, b: { buffer: Buf; bytesPerRow?: number }, size: GPUExtent3DStrict) {
      const t = a.texture as unknown as Tex, [w, h] = sizeOf(size), bright = t.format !== 'rgba8unorm' && t.format !== 'bgra8unorm', o = b.buffer; if (!o.pbo) o.pbo = gl.createBuffer(); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, o.pbo);
      if (!o.way || o.way.w * o.way.h !== w * h) gl.bufferData(gl.PIXEL_PACK_BUFFER, w * h * 4, gl.STREAM_READ); o.way = { w, h, row: b.bytesPerRow ?? w * 4, bright, format: t.format }; readFrom(bright ? squeezed(t, w, h) : t, bright ? 0 : a.mipLevel ?? 0, 0, () => { gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, 0); }); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    },
  };
  let ferry: WebGLBuffer | null = null, ferryRoom = 0;
  function ferryBlocks(a: GPUTexture, b: GPUTexture, level: number, layer = 0): void {
    const from = a as unknown as Tex, to = b as unknown as Tex, w = Math.max(1, to.width >> level), h = Math.max(1, to.height >> level), n = ((w + 3) >> 2) * ((h + 3) >> 2) * 16; ferry ??= gl.createBuffer();
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, ferry); if (n > ferryRoom) gl.bufferData(gl.PIXEL_PACK_BUFFER, ferryRoom = n, gl.STREAM_COPY); readFrom(from, 0, 0, () => { gl.readPixels(0, 0, (w + 3) >> 2, (h + 3) >> 2, gl.RGBA_INTEGER, gl.UNSIGNED_INT, 0); }); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    work(to); gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, ferry); if (to.target === gl.TEXTURE_2D) gl.compressedTexSubImage2D(to.target, level, 0, 0, w, h, how(to.format)[0], n, 0); else gl.compressedTexSubImage3D(to.target, level, 0, 0, layer, w, h, 1, how(to.format)[0], n, 0); gl.bindBuffer(gl.PIXEL_UNPACK_BUFFER, null);
  }
  const waiting: { sync: WebGLSync | null; ok(): void }[] = []; let looking = false;
  /** Resolves when the card has done everything it was told so far. */
  const done = () => new Promise<void>(ok => { waiting.push({ sync: gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0), ok }); gl.flush(); if (!looking) { looking = true; setTimeout(look, 1); } });
  function look(): void {
    while (waiting.length) { const { sync, ok } = waiting[0]; if (!gone && sync && gl.clientWaitSync(sync, 0, 0) === gl.TIMEOUT_EXPIRED) break; if (sync) gl.deleteSync(sync); waiting.shift(); ok(); }
    looking = waiting.length > 0; if (looking) setTimeout(look, 2);
  }
  const queue = {
    writeBuffer, writeTexture, copyExternalImageToTexture, onSubmittedWorkDone: done,
    submit() { pictures++; for (const v of once) { for (const f of v.fbos?.values() ?? []) { if (frame === f) frame = undefined; gl.deleteFramebuffer(f); } v.fbos = null; } once.length = 0; },
  };

  let lose!: (i: GPUDeviceLostInfo) => void; const lost = new Promise<GPUDeviceLostInfo>(ok => { lose = ok; });
  canvas.addEventListener('webglcontextlost', e => { e.preventDefault(); if (gone) return; gone = true; look(); lose({ reason: 'unknown', message: 'the WebGL context was lost' } as GPUDeviceLostInfo); });
  const screen: View = { tex: { width: 0, height: 0 } as Tex, mip: 0, mips: 1, layer: 0, fbos: null, screen: true }, sheet = { createView: () => screen };
  const extra: Extra = {
    gl, names, memory: () => ({ ...memory }), knows: f => f in FORMAT, each: f => how(f)[3], blocks: ferryBlocks, read(t, x = 0, y = 0, w = t.width, h = t.height) { const px = new Uint8Array(w * h * 4); readFrom(t as unknown as Tex, 0, 0, () => { gl.readPixels(x, y, w, h, gl.RGBA, gl.UNSIGNED_BYTE, px); }); return px; }, context: { configure() { /* nothing to set */ }, getCurrentTexture: () => sheet } as unknown as GPUCanvasContext,
    patch: patchGl, many: !!multi, inset(b, x, y, w, h, from) { const t = b as unknown as Buf; reading(t); send(t, x, y, w, h, from, 0); },
    async readLater(t, x, y, w, h) {
      const b = gl.createBuffer(), px = new Uint8Array(w * h * 4); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, b); gl.bufferData(gl.PIXEL_PACK_BUFFER, px.length, gl.STREAM_READ); readFrom(t as unknown as Tex, 0, 0, () => { gl.readPixels(x, y, w, h, gl.RGBA, gl.UNSIGNED_BYTE, 0); }); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      await done(); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, b); gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, px); gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null); gl.deleteBuffer(b); return px;
    },
    both(a, b) { target(frameOf(a as unknown as View, b as unknown as View)); return gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE; },
    async open(file) {
      if (new DataView(file).getUint32(0) !== 0x0061736d) throw new Error('gl/naga.wasm: this is another file'); try { naga ??= await openTranslator(file); } catch (e) { throw new Error(`WebGL: the translator does not start: ${(e as Error).message}`); }
    },
    async settled(spare) { const all: string[] = []; for (let p; (p = opening.shift());) { while (!compiled(p)) await pause(8); if (!works(p) && p.own.why && !spare?.test(p.label)) all.push(`${p.label}: ${p.own.why}`); rehearse(p); } const e = gl.getError(); if (e === gl.OUT_OF_MEMORY) onError('out of memory', true); else if (e && e !== gl.CONTEXT_LOST_WEBGL) onError(`WebGL error 0x${e.toString(16)}`, false); if (all.length) throw new Error(`WebGL: ${all.join('\n')}`); },
  };
  const device = {
    features: new Set<string>(), limits: {}, queue, lost, addEventListener() { /* errors go to onError */ }, createBuffer, createTexture, createSampler, createBindGroup, createShaderModule, createRenderPipeline, createRenderPipelineAsync,
    createBindGroupLayout: (d: unknown) => d, createPipelineLayout: (d: unknown) => d, createCommandEncoder: () => encoder, destroy() { gone = true; look(); gl.getExtension('WEBGL_lose_context')?.loseContext(); },
  };
  return { device: device as unknown as GPUDevice, queue: queue as unknown as GPUQueue, format: 'bgra8unorm', hdr: float ? 'rg11b10ufloat' : 'rgba16float', pack: null, timestamps: false, adapter: names, software: /swiftshader|llvmpipe|basic render/i.test(names), lost, gl: extra };
}
