/** What WebGL 2 cannot do in a shader, said in another way. The shaders stay as they are, this runs over their text just before it is translated; and over the translation. */
import type { Stage } from './naga.ts';

/** Width of the textures that stand in for tables; as the shift and the mask in `tables`. */
export const TABLE_WIDTH = 1024;
/** Items of tables: how many texels of four numbers each, and how one is put together. Whole numbers are stored as plain floats, 24 bits fit. What only tells the motion of a surface is left out. */
const ITEMS: Record<string, [number, (t: string[]) => string]> = {
  vec4f: [1, t => t[0]],
  Inst: [3, ([a, b, c]) => `Inst(${a}.xyz, ${a}.w, ${b}, u32(${c}.x), u32(${c}.y), ${c}.z, ${c}.w)`],
  Dyn: [8, t => `Dyn(${t[0]}, ${t[1]}, ${t[2]}, vec4f(0.0), vec4f(0.0), vec4f(0.0), ${t[6]}, ${t[7]})`],
  Puff: [4, t => `Puff(${t})`], Glow: [3, t => `Glow(${t})`],
};
/** Storage buffers become float textures. */
function tables(code: string): string {
  for (const [all, at, name, type] of code.matchAll(/(@group\(\d\) @binding\(\d\)) var<storage, read> (\w+): array<(\w+)>;/g)) {
    const item = ITEMS[type]; if (!item) throw new Error(`no way to read a table of ${type}, see gl/patch.ts`); const [n, make] = item;
    code = code.replaceAll(new RegExp(`\\b${name}\\[([^\\]]+)\\]`, 'g'), `${name}_at($1)`).replace(all, `${at} var ${name}_: texture_2d<f32>;
fn ${name}_t(n: u32) -> vec4f { return textureLoad(${name}_, vec2i(vec2u(n & ${TABLE_WIDTH - 1}u, n >> ${Math.log2(TABLE_WIDTH)}u)), 0); }
fn ${name}_at(i: u32) -> ${type} { ${n > 1 ? `let n = i * ${n}u; ` : ''}return ${make(Array.from({ length: n }, (_, k) => `${name}_t(${n > 1 ? `n + ${k}u` : 'i'})`)).replace(/(\w+_t\(n \+ \du\))\.xyz, \1\.w/, '$1.xyz, $1.w')}; }`);
  }
  return code;
}
/** Heights are whole numbers of 16 bits here, as they were in their files: half the memory. Metres = number * RISE + DEEP. */
export const RISE = 0.025, DEEP = -48;
function heights(code: string): string {
  let c = code.replace(/var (heightTex|farTex): texture_2d<f32>;/g, 'var $1: texture_2d<u32>;'); if (c === code) return code;
  for (const key of ['textureLoad(heightTex, ', 'textureLoad(farTex, ']) for (let i = 0; (i = c.indexOf(key, i)) >= 0;) { let j = i + key.length; for (let open = 1; open; j++) open += c[j] === '(' ? 1 : c[j] === ')' ? -1 : 0; if (!c.startsWith('.r', j)) throw new Error('heights are read in another way, see gl/patch.ts'); const now = `metres(${c.slice(i, j)}.r)`; c = c.slice(0, i) + now + c.slice(j + 2); i += now.length; }
  return `${c}\nfn metres(v: u32) -> f32 { return f32(v) * ${RISE} - ${(-DEEP).toFixed(1)}; }\n`;
}
/** The light way never asks how a surface moves, and here the vertices do not work it out either. */
function still(code: string): string {
  const key = 'frame.prevViewProj * vec4f('; let out = '', at = 0;
  for (let i; (i = code.indexOf(key, at)) >= 0;) { let j = i + key.length; for (let open = 1; open; j++) open += code[j] === '(' ? 1 : code[j] === ')' ? -1 : 0; out += `${code.slice(at, i)}vec4f(0.0, 0.0, 0.0, 1.0)`; at = j; }
  return (out + code.slice(at)).replace(/ let q = skin\(j, w, at \+ half\);/, '').replace(/ let pq = row3\(q\.a[^;]*;/, '').replace(/ let q = [^;]*swell\(x, frame\.sunE\.w[^;]*;/, '');
}
/** Which samples of a pixel are covered cannot be said here, only how many. So two detail levels that change places do not share the samples: the new one
 *  comes up over the old one, which stays whole until then, and nothing shines through. */
const SHARE = /struct Shared \{[^}]*\}\nfn share\([\s\S]*?\n\}\n/, MASK = 'var mask = 15u; if (CUT || i.tint.a != 0.0) { mask = share(i.tint.a, here, i.pos); if (mask == 0u) { discard; } }', LAST = 'return Shared(vec4f(out.c.rgb, 1.0), mask);';
function share(code: string): string {
  if (!code.includes('fn share(')) return code; if (!SHARE.test(code) || !code.includes(MASK) || !code.includes(LAST)) throw new Error('the sharing of samples has changed, see gl/patch.ts');
  return code.replace(SHARE, `override FADE = true;
struct Shared { @location(0) c: vec4f }
fn share(f: f32, a: f32, frag: vec4f) -> f32 { return clamp(ceil(4.0 * a * min(select(2.0 - 2.0 * f, -2.0 * f, f < 0.0), 1.0) - ign(frag.xy, 0.0)), 0.0, 4.0) * 0.25; }
`).replace(MASK, 'var mask = 1.0; if (CUT || (FADE && i.tint.a != 0.0)) { mask = share(i.tint.a, here, i.pos); if (mask == 0.0) { discard; } }').replace(LAST, 'return Shared(vec4f(out.c.rgb, mask));');
}
/** Four neighbours one by one; what is made of them does not ask for their order. */
function gather(code: string): string {
  if (!code.includes('textureGather(')) return code; const line = code.indexOf('let a = textureGather(');
  return (code.slice(0, line) + `let most = vec2i(textureDimensions(src)) - 1; let p0 = vec2i(floor(i.uv * vec2f(textureDimensions(src)) - 0.5));
      let q0 = textureLoad(src, clamp(p0, vec2i(0), most), 0); let q1 = textureLoad(src, clamp(p0 + vec2i(1, 0), vec2i(0), most), 0); let q2 = textureLoad(src, clamp(p0 + vec2i(0, 1), vec2i(0), most), 0); let q3 = textureLoad(src, clamp(p0 + 1, vec2i(0), most), 0); ` + code.slice(line))
    .replace(/textureGather\((\d), src, s, i\.uv\)/g, 'vec4f(q0[$1], q1[$1], q2[$1], q3[$1])');
}
/** Leaves and grass are cut less the farther away they are, by the level of their picture that is seen there. A picture of half the size is one level behind (`coarser`). It gets that one close by
 *  as well, although a large picture would not: thin stems have been averaged with the air beside them, and would not pass otherwise. */
function cut(code: string, coarser: number): string {
  const line = 'let s = a * (1.0 + mip * keen);'; if (!coarser || !code.includes('fn cutAlpha(')) return code; if (!code.includes(line)) throw new Error('the cut of leaves has changed, see gl/patch.ts'); return code.replace(line, `let s = a * (1.0 + (mip + ${coarser.toFixed(1)}) * keen);`);
}
export const patchGl = (code: string, coarser = 0): string => gather(share(still(heights(tables(cut(code, coarser))))));

/** GLSL leaves open what smoothstep does between edges that fall, from 1 down to 0, and the shaders have dozens of those. Most phones do what one expects, but nobody has to: so it is written out, at the same cost. */
const EASED = ['float', 'vec2', 'vec3', 'vec4'].map(t => `${t} eased(${t} a, ${t} b, ${t} x) { ${t} t = clamp((x - a) / (b - a), ${t}(0.0), ${t}(1.0)); return t * t * (3.0 - 2.0 * t); }\n`).join(''), PRECISION = 'precision highp int;\n';

/** `upright`: straight onto the screen, whose first row is the lowest one; all other pictures are drawn upside down, so that they lie in memory as they do with WebGPU.
 *  `clip`: depth runs from 0 to 1 as it does there (EXT_clip_control), so far things keep their fine steps. */
export function finishGl(s: Stage, vertex: boolean, upright: boolean, clip: boolean): string {
  let c = s.code;
  if (vertex) {
    const line = 'gl_Position.yz = vec2(-gl_Position.y, gl_Position.z * 2.0 - gl_Position.w);'; if (!c.includes(line)) throw new Error('the translator writes another last line, see gl/patch.ts');
    c = c.replaceAll(line, `${upright ? '' : 'gl_Position.y = -gl_Position.y; '}${clip ? '' : 'gl_Position.z = gl_Position.z * 2.0 - gl_Position.w;'}`);
  }
  if (/\bsmoothstep\(/.test(c)) { if (!c.includes(PRECISION)) throw new Error('the translator writes another head, see gl/patch.ts'); c = c.replace(/\bsmoothstep\(/g, 'eased(').replace(PRECISION, PRECISION + EASED); }
  // the shadow map has one level only, and most chips are slower when they are told the slopes
  return c.replace(/textureGrad\((.*), vec2\(0\.0\), vec2\(0\.0\)\);/g, 'texture($1);');
}
