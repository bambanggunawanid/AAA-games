/** What WebGL 2 cannot do in a shader, said in another way. The shaders stay as they are, this runs over their text just before it is translated; and over the translation. */
import type { Stage } from './naga.ts';
import { BONED, MATERIALS, MATERIAL, MESHES, MOVED, PAGE } from './pieces.ts';

/** Width of the textures that stand in for tables; as the shift and the mask in `tables`. */
export const TABLE_WIDTH = 1024;
/** Items of tables: how many texels of four numbers each, and how one is put together. Whole numbers are stored as plain floats, 24 bits fit. What only tells the motion of a surface is left out, and is not sent either (scene.ts). */
const ITEMS: Record<string, [number, (t: string[]) => string]> = {
  vec4f: [1, t => t[0]], u32: [1, t => t[0]],
  Inst: [3, ([a, b, c]) => `Inst(${a}.xyz, ${a}.w, ${b}, u32(${c}.x), u32(${c}.y), ${c}.z, ${c}.w)`],
  Dyn: [5, t => `Dyn(${t[0]}, ${t[1]}, ${t[2]}, vec4f(0.0), vec4f(0.0), vec4f(0.0), ${t[3]}, ${t[4]})`],
  Puff: [4, t => `Puff(${t})`], Glow: [3, t => `Glow(${t})`],
};
/** Storage buffers become float textures. */
function tables(code: string): string {
  for (const [all, at, name, type] of code.matchAll(/(@group\(\d\) @binding\(\d\)) var<storage, read> (\w+): array<(\w+)>;/g)) {
    const item = ITEMS[type]; if (!item) throw new Error(`no way to read a table of ${type}, see gl/patch.ts`); const [n, make] = item;
    code = code.replaceAll(new RegExp(`\\b${name}\\[([^\\]]+)\\]`, 'g'), `${name}_at($1)`).replace(all, `${at} var ${name}_: texture_2d<${type === 'u32' ? 'u32' : 'f32'}>;
fn ${name}_t(n: u32) -> ${type === 'u32' ? 'u32' : 'vec4f'} { return textureLoad(${name}_, vec2i(vec2u(n & ${TABLE_WIDTH - 1}u, n >> ${Math.log2(TABLE_WIDTH)}u)), 0)${type === 'u32' ? '.r' : ''}; }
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
/** Rewrites every piece of a shader that begins like this and ends where its bracket is closed. */
function calls(code: string, key: string, to: (all: string) => string): string {
  let out = '', at = 0; for (let i; (i = code.indexOf(key, at)) >= 0;) { let j = i + key.length; for (let open = 1; open; j++) open += code[j] === '(' ? 1 : code[j] === ')' ? -1 : 0; out += code.slice(at, i) + to(code.slice(i, j)); at = j; } return out + code.slice(at);
}
/** Where a corner works out its place of a picture ago. */
const BEFORE = 'frame.prevViewProj * vec4f(';
/** The light way never asks how a surface moves, and here the vertices do not work it out either. */
function still(code: string): string {
  const none = code.includes('var<private> which: u32;') ? 'which' : 'vec4f(0.0, 0.0, 0.0, 1.0)'; return calls(code, BEFORE, () => none).replace(/ let q = skin\(j, w, at \+ half\);/, '').replace(/ let pq = row3\(q\.a[^;]*;/, '').replace(/ let q = [^;]*swell\(x, frame\.sunE\.w[^;]*;/, '');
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
/** Things are told apart by their corners (gl/pieces.ts), so that many of them can be drawn with one call: a corner knows its page, the page its mesh and material, and the lists say which thing it is this time.
 *  The number of the material goes on to the pixels, and there it finds its numbers and pictures. */
const PIECES = `var<private> which: u32; var<private> layers: vec3u;
fn own(n: u32) { let a = mats[n * 4u + 1u]; let b = mats[n * 4u + 2u]; let c = mats[n * 4u + 3u]; let l = u32(c.x); which = n; layers = vec3u(l & 255u, (l >> 8u) & 255u, l >> 16u); mat = Mat(mats[n * 4u], a.x, a.y, a.z, a.w, b.xyz, b.w, c.x, c.y, c.z, c.w); }
fn listOf(p: u32) -> u32 { own((p >> 16u) & 1023u); return lists[${MOVED}u + u32(view.opts.y) * ${MESHES}u + (p & 0xffffu)]; }
fn standing(corner: u32, n: u32) -> u32 { return lists[(listOf(pages[corner >> ${PAGE}u]) & 0xfffffu) + n]; }
fn moving(corner: u32, n: u32) -> u32 { return lists[(listOf(pages[corner >> ${PAGE}u]) >> 20u) + n]; }
`;
function pieces(code: string): string {
  let c = code; const swap = (what: string, a: string | RegExp, b: string) => { const n = c.replace(a, b); if (n === c) throw new Error(`${what} is not where it was, see gl/patch.ts`); c = n; }, mat = '@group(2) @binding(0) var<uniform> mat: Mat;'; if (!c.includes(mat)) return c;
  if (/\bmat\.(cut|rock)\b/.test(c)) throw new Error('mat.cut and mat.rock say something else with WebGL, see `material` in gl/pieces.ts');
  swap('the material', mat, `@group(2) @binding(0) var<uniform> mats: array<vec4f, ${MATERIALS * MATERIAL / 4}>;\nvar<private> mat: Mat;\n@group(1) @binding(4) var<storage, read> pages: array<u32>;\n${c.includes('lists: array<u32>') ? '' : '@group(1) @binding(5) var<storage, read> lists: array<u32>;\n'}${PIECES}`);
  for (const t of ['tBase', 'tNormal', 'tOrm']) swap(t, `var ${t}: texture_2d<f32>;`, `var ${t}: texture_2d_array<f32>;`); swap('the colour', /textureSample\(tBase, sAniso, i\.uv\)/g, 'textureSample(tBase, sAniso, i.uv, layers.x)');
  // where a surface has no picture for its roughness all of it is 1, whatever is read; and it knows by itself when there is none for its normals
  c = c.replace(/textureSample\(tNormal, sAniso, i\.uv\)/g, 'textureSample(tNormal, sAniso, i.uv, layers.y)').replace(/textureSample\(tOrm, sAniso, i\.uv\)/g, 'max(textureSample(tOrm, sAniso, i.uv, layers.z), vec4f(mat.rock))');
  for (const [kind, id] of [['inst', 'standing(corner, n)'], ['dyn', 'moving(corner, n)'], ['skin', `moving(corner + ${BONED << PAGE}u, n)`]]) if (c.includes(`fn vs_${kind}(`)) swap(`the corners (${kind})`, new RegExp(`(@vertex fn vs_${kind}(?:_s)?\\(i: VI, .*?)(?:@location\\(5\\)|@builtin\\(instance_index\\)) id: u32\\)( -> (\\w+) \\{)`, 'g'), `$1@builtin(vertex_index) corner: u32, @builtin(instance_index) n: u32)$2 let id = ${id};`);
  // every part of somebody with bones has a row of its own, because each has another colour. In his shadow all parts are one and have the numbers of the first, which is skin: so a shirt that flutters throws the shadow of one that does not
  if (c.includes('fn vs_skin(')) swap('the shadow of a shirt', 'let s = skin(j, w, u32(o.extra.y)); return caster(row3(s.a, s.b, s.c, vec4f(flap(i.p, octDecode(i.n), i.c, o, frame.sun.w), 1.0)), i.uv);', 'let s = skin(j, w, u32(o.extra.y)); return caster(row3(s.a, s.b, s.c, vec4f(i.p, 1.0)), i.uv);');
  if (c.includes('fn vs_skin(')) swap('the parts', `n: u32) -> VO { let id = moving(corner + ${BONED << PAGE}u, n);`, `n: u32) -> VO { let id = moving(corner + ${BONED << PAGE}u, n) + (pages[(corner >> ${PAGE}u) + ${BONED}u] >> 26u);`);
  // it takes the way on which the place of a picture ago would go; where that carries something else already (shade.ts) there is one more
  const free = c.includes(BEFORE), pixels = /(@fragment fn \w+\(i: VO[^{]*\{)/g; if (free) { swap('the way to the pixels', /@location\((\d)\) prev: vec4f/, '@location($1) @interpolate(flat) prev: u32'); swap('the place before', /\bi\.prev\)/g, 'vec4f(0.0))'); swap('the surface', pixels, '$1 own(i.prev);'); }
  else {
    const vo = /struct VO \{[^}]*/.exec(c)?.[0] ?? '?', next = 1 + Math.max(...[...vo.matchAll(/@location\((\d+)\)/g)].map(m => +m[1])); swap('the way to the pixels', vo, `${vo.replace(/,?\s*$/, '')}, @location(${next}) @interpolate(flat) stuff: u32 `); swap('the surface', pixels, '$1 own(i.stuff);');
    c = calls(c, 'return VO(', all => `${all.slice(0, -1)}, which)`);
  }
  swap('the shadow', 'struct SO { @builtin(position) pos: vec4f, @location(0) uv: vec2f }', 'struct SO { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) layer: u32 }'); swap('the shadow of a corner', /return SO\(c, ([\w.]+)\);/g, 'return SO(c, $1, layers.x);'); swap('the shadow of a leaf', /(@fragment fn fs_s\(i: SO\) \{)/, '$1 layers.x = i.layer;');
  return c;
}
export const patchGl = (code: string, coarser = 0): string => gather(share(still(heights(tables(pieces(cut(code, coarser)))))));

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
