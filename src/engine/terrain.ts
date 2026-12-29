/** Terrain: a quadtree of grid patches that morph between levels, heights read in the vertex shader. */
import { type Gpu, type Slot, U, T, buffer, dataTexture, generateMips, layout, layoutEntry, mipCount, shader, write } from './gpu.ts';
import { FRAME, MATHS } from './wgsl/common.ts';
import { DEPTH, DEPTHS, GBUFFER, GROUND } from './wgsl/gbuffer.ts';
import type { Surface } from './surface.ts';
import type { Rings } from './rings.ts';
import { FAR, FAR_N, NEAR, NEAR_N, type Land } from './land.ts';
import { QUADS as FEW, SKIRT, type Patches, createPatches } from './patches.ts';
import { halves } from './atmosphere.ts';
import { packerOf } from './gl/pack.ts';
import { DEEP, RISE } from './gl/patch.ts';
import type { V3 } from './math.ts';
import type { Sight } from './sight.ts';

export const GROUND_SLOTS: Slot[] = ['tex-uf', 'tex-uf', 'tex', 'tex', 'tex', 'tex', 'tex', 'array', 'array'];
const LEAF = 32, QUADS = 32, LEVELS = 10, MAX_NODES = 700;

/** Height function of the vertex shader; also used by the grass and by the lighting pass (needs heightTex, farTex, roadTex). */
export const HEIGHT = /* wgsl */`
fn hNear(x: vec2f, mip: i32) -> f32 {
  let n = NEAR_N / f32(1 << u32(mip)); let u = clamp((x / NEAR + 0.5) * n - 0.5, vec2f(0.0), vec2f(n - 1.001)); let i = vec2i(u); let f = u - vec2f(i);
  let a = textureLoad(heightTex, i, mip).r; let b = textureLoad(heightTex, i + vec2i(1, 0), mip).r; let c = textureLoad(heightTex, i + vec2i(0, 1), mip).r; let d = textureLoad(heightTex, i + vec2i(1, 1), mip).r;
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
fn hFar(x: vec2f, mip: i32) -> f32 {
  let n = FAR_N / f32(1 << u32(mip)); let u = clamp((x / FAR + 0.5) * n - 0.5, vec2f(0.0), vec2f(n - 1.001)); let i = vec2i(u); let f = u - vec2f(i);
  let a = textureLoad(farTex, i, mip).r; let b = textureLoad(farTex, i + vec2i(1, 0), mip).r; let c = textureLoad(farTex, i + vec2i(0, 1), mip).r; let d = textureLoad(farTex, i + vec2i(1, 1), mip).r;
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
// smooth surface through the samples (cubic B-spline), so that two-metre data does not show its facets up close
fn hSmooth(x: vec2f) -> f32 {
  let u = clamp((x / NEAR + 0.5) * NEAR_N - 0.5, vec2f(2.0), vec2f(NEAR_N - 4.0)); let i = floor(u); let f = u - i; let g = 1.0 - f;
  let w0 = g * g * g / 6.0; let w1 = (4.0 - 6.0 * f * f + 3.0 * f * f * f) / 6.0; let w2 = (4.0 - 6.0 * g * g + 3.0 * g * g * g) / 6.0; let w3 = f * f * f / 6.0;
  let wx = array<f32, 4>(w0.x, w1.x, w2.x, w3.x); let wy = array<f32, 4>(w0.y, w1.y, w2.y, w3.y); var h = 0.0;
  for (var j = 0; j < 4; j++) { for (var k = 0; k < 4; k++) { h += textureLoad(heightTex, vec2i(i) + vec2i(k - 1, j - 1), 0).r * wx[k] * wy[j]; } }
  return h;
}
fn isNear(x: vec2f) -> bool { return max(abs(x.x), abs(x.y)) < NEAR * 0.5 - 1.5; }
`;

const CODE = /* wgsl */`${FRAME}${MATHS}
struct View { viewProj: mat4x4f, opts: vec4f }
@group(1) @binding(0) var<uniform> view: View;
${GBUFFER}${GROUND}${DEPTHS}${HEIGHT}
struct VO { @builtin(position) pos: vec4f, @location(0) wp: vec3f, @location(1) prev: vec4f }
fn heightAt(x: vec2f, level: i32) -> f32 {
  if (!isNear(x)) { return hFar(x, clamp(level - 5, 0, 5)); }
  if (level <= 1) { return hSmooth(x); }
  return hNear(x, min(level - 1, 6));
}
// a corner of a level on its way to the next coarser one, as far as its distance asks for: place, and how far it has come
fn corner(x: vec2f, step: f32, level: i32) -> vec4f {
  let h = heightAt(x, level); let far = step * ${QUADS * 2}.0 * SPLIT; let m = smoothstep(far * 0.72, far * 0.96, distance(vec3f(x.x, h, x.y), frame.cam.xyz)); if (m <= 0.0) { return vec4f(x.x, h, x.y, 0.0); }
  let odd = fract(x / step * 0.5) * 2.0 * step; let to = heightAt(x - odd, level + 1); let y = x - odd * m; return vec4f(y.x, mix(h, to, m), y.y, m);
}
@vertex fn vs(@builtin(vertex_index) vi: u32, @location(0) node: vec4f) -> VO {   // node: x, z, size, level
  let g = vec2f(f32(vi % ${QUADS + 1}u), f32(vi / ${QUADS + 1}u)); let step = node.z / ${QUADS}.0; let level = i32(node.w);
  var c = corner(node.xy + g * step, step, level); var down = f32(level) + c.w;
  // whoever has come all the way goes on just as the next level does: patches that meet would not fit together otherwise, and what lies behind the land shone through the slits
  if (c.w >= 1.0) { c = corner(c.xz, step * 2.0, level + 1); down += c.w; } let x = c.xz; var h = c.y;
  if (isNear(x)) { // duck under the road mesh, which draws the ground up to six metres beside the asphalt
    let r = textureSampleLevel(roadTex, sLinear, x / NEAR + 0.5, 0.0).x; h -= 0.45 * (1.0 - smoothstep(4.6, 6.3, r)) + down * 0.25 * (1.0 - smoothstep(6.0, 9.0, r));
  }
  let p = vec3f(x.x, h, x.y);
  return VO(view.viewProj * vec4f(p, 1.0), p, frame.prevViewProj * vec4f(p, 1.0));
}
@fragment fn fs(i: VO) -> GOut {
  let gx = dpdx(i.wp); let gy = dpdy(i.wp); let a = textureSample(normalTex, sAniso, i.wp.xz / NEAR + 0.5).xy; let b = textureSample(farNormalTex, sAniso, i.wp.xz / FAR + 0.5).xy;
  let xy = select(b, a, isNear(i.wp.xz)) * 2.0 - 1.0; let base = vec3f(xy.x, sqrt(max(0.0, 1.0 - dot(xy, xy))), xy.y);
  let dist = distance(i.wp, frame.cam.xyz); var edge = 60.0; if (isNear(i.wp.xz)) { edge = textureSampleLevel(roadTex, sLinear, i.wp.xz / NEAR + 0.5, 0.0).x; }
  var p = i.wp; var prev = i.prev; var dark = 0.0; if (RELIEF > 0 && dist < 14.0) { let k = dipLand(i.wp, base, dist, edge, gx, gy, 1.0); p += k.by; dark = k.shadow; prev = beneath(i.wp, base, k.down); }
  let c = cover(p, base, dist, edge, gx, gy);
  return gOut(c.albedo, c.ao, c.n, c.rough, vec4f(dark, c.trans, M_FIELD, 0.0), i.pos, prev);
}`;

/** The corners of the light way: squares of patches.ts, 81 corners each and then two strips of 18 for the skirts, which hang down on the two sides that face the lens. Every corner lies on the same surface whatever
 *  the size of its square; two neighbours of different sizes differ only between their corners, and that crack is what the skirts close. */
const SQUARES = /* wgsl */`fn landAt(x: vec2f) -> f32 { // the same as corners() in patches.ts
  if (!isNear(x)) { return hFar(x, 0); } return hSmooth(x) - 0.45 * (1.0 - smoothstep(4.6, 6.3, textureSampleLevel(roadTex, sLinear, x / NEAR + 0.5, 0.0).x));
}
@vertex fn vs(@builtin(vertex_index) vi: u32, @location(0) node: vec4f) -> VO {   // node: x, z, size, how far it has the shape of the next larger square
  var g = vec2f(f32(vi % ${FEW + 1}u), f32(vi / ${FEW + 1}u)); var low = 0.0;
  if (vi >= ${(FEW + 1) ** 2}u) {
    let k = vi - ${(FEW + 1) ** 2}u; let along = f32((k % ${(FEW + 1) * 2}u) >> 1u); low = f32(k & 1u); let across = k >= ${(FEW + 1) * 2}u; let mid = node.xy + node.z * 0.5;
    if (across) { let far = frame.cam.z > mid.y; g = vec2f(select(${FEW}.0 - along, along, far), select(0.0, ${FEW}.0, far)); } else { let far = frame.cam.x > mid.x; g = vec2f(select(0.0, ${FEW}.0, far), select(along, ${FEW}.0 - along, far)); }
  }
  let step = node.z / ${FEW}.0; let odd = fract(g * 0.5) * 2.0; let x = node.xy + (g - odd * node.w) * step; var h = landAt(node.xy + g * step); if (node.w > 0.0 && any(odd > vec2f(0.0))) { h = mix(h, landAt(node.xy + (g - odd) * step), node.w); }
  let p = vec3f(x.x, h - low * (${SKIRT[0].toFixed(3)} + ${SKIRT[1].toFixed(4)} * distance(vec3f(x.x, h, x.y), frame.cam.xyz)), x.y); return VO(view.viewProj * vec4f(p, 1.0), p, frame.prevViewProj * vec4f(p, 1.0));
}
`;

/** Pixels by which a square may miss the land, as the root of the mean square. */
const MISSED = 0.9;
/** Triangles of one square. All quads are cut the same way, so that a square and its four children have the very same surface where they change places. */
function squareIndex(): Uint16Array {
  const out: number[] = [], R = FEW + 1; for (let j = 0; j < FEW; j++) for (let i = 0; i < FEW; i++) { const a = j * R + i, b = a + 1, c = a + R, d = c + 1; out.push(a, c, d, a, d, b); }
  for (let side = 0; side < 2; side++) for (let k = 0; k < FEW; k++) { const a = R * R + side * R * 2 + k * 2; out.push(a, a + 1, a + 3, a, a + 3, a + 2); } return new Uint16Array(out);
}

/** A strip of a ring: the land from straight above, whatever stands on it. The road is painted over it afterwards. */
const PAINT = /* wgsl */`${FRAME}${MATHS}
struct View { viewProj: mat4x4f, opts: vec4f }
@group(1) @binding(0) var<uniform> view: View;
${GBUFFER}${GROUND}${HEIGHT}
struct VO { @builtin(position) pos: vec4f, @location(0) x: vec2f }
@vertex fn vs(@builtin(vertex_index) i: u32) -> VO { let q = vec2f(f32(i & 1u), f32(i >> 1u)); return VO(vec4f(q.x * 2.0 - 1.0, 1.0 - q.y * 2.0, 0.5, 1.0), mix(view.rect.xy, view.rect.zw, q)); }
@fragment fn fs(i: VO) -> GOut {
  let near = isNear(i.x); var h: f32; if (near) { h = hNear(i.x, i32(view.more.z)); } else { h = hFar(i.x, 0); } let wp = vec3f(i.x.x, h, i.x.y); here = wp; let gx = dpdx(wp); let gy = dpdy(wp);
  let a = textureSample(normalTex, sAniso, wp.xz / NEAR + 0.5).xy; let b = textureSample(farNormalTex, sAniso, wp.xz / FAR + 0.5).xy; let xy = select(b, a, near) * 2.0 - 1.0; let base = vec3f(xy.x, sqrt(max(0.0, 1.0 - dot(xy, xy))), xy.y);
  var edge = 60.0; if (near) { edge = textureSampleLevel(roadTex, sLinear, wp.xz / NEAR + 0.5, 0.0).x; }
  let c = cover(wp, base, 0.0, edge, gx, gy); return gOut(c.albedo, c.ao, c.n, c.rough, vec4f(0.0, c.trans, M_FIELD, 0.0), i.pos, i.pos);
}`;

/** The land in the light way. Its corners bring along what changes slowly. */
const DRAW = (light: string): string => {
  const end = 'return VO(view.viewProj * vec4f(p, 1.0), p, frame.prevViewProj * vec4f(p, 1.0));', corners = SQUARES; if (!corners.includes(end)) throw new Error('the corners of the land have changed, see terrain.ts');
  return /* wgsl */`${FRAME}${MATHS}
struct View { viewProj: mat4x4f, opts: vec4f }
@group(1) @binding(0) var<uniform> view: View;
${GROUND.slice(0, GROUND.indexOf('struct Cover'))}${HEIGHT}${light}
struct VO { @builtin(position) pos: vec4f, @location(0) wp: vec3f, @location(1) air: vec4f, @location(2) soft: vec4f }        // air: see airOf. soft: the wide noises of cover(), 1 below the bridge, blurred shade of the trees
${corners.replace(end, `let q = p.xz - rings.bridge.xy; let along = dot(q, rings.bridge.zw); let under = abs(q.x * rings.bridge.w - q.y * rings.bridge.z) < rings.deck.y && along > -1.0 && along < rings.deck.x + 1.0 && p.y < rings.deck.z + rings.deck.w * along - 1.5;
  return VO(view.viewProj * vec4f(p, 1.0), p, airOf(p), vec4f(fbm2(p.xz / 90.0), fbm2(p.xz / 13.0 + 40.0), select(0.0, 1.0, under), 1.0 - 0.8 * textureSampleLevel(lightTex, sLinear, p.xz / NEAR + 0.5, 0.0).g));`)}
// Ground that no ring holds: far hills, what lies below the bridge, and all of it in the first picture after a jump. As cover(), but out of the middle colours of the tiles
fn bare(wp: vec3f, gx: vec2f, gy: vec2f, big: f32, mid: f32) -> Ground {
  let near = max(abs(wp.x), abs(wp.z)) < NEAR * 0.5 - 2.0; let size = select(FAR, NEAR, near); let uv = wp.xz / size + 0.5; var xy: vec2f; var c: vec4f; var l: vec4f; var sun = 1.0;
  if (near) { xy = textureSampleGrad(normalTex, sAniso, uv, gx / size, gy / size).xy; } else { xy = textureSampleGrad(farNormalTex, sAniso, uv, gx / size, gy / size).xy; }
  xy = xy * 2.0 - 1.0; let base = vec3f(xy.x, sqrt(max(0.0, 1.0 - dot(xy, xy))), xy.y); let slope = 1.0 - base.y;
  if (near) { c = textureSampleLevel(controlTex, sLinear, uv, 0.0); l = textureSampleLevel(lightTex, sLinear, uv, 0.0); if (!BAKED) { sun = textureSampleLevel(zSunvis, sLinear, uv, 0.0).r * (1.0 - 0.8 * l.g); } }
  else { let shade = sat(0.5 - 0.9 * dot(base.xz, vec2f(0.6, 0.8)) + (big - 0.5) * 1.6); c = vec4f(sat(1.0 - shade), shade * 0.9, 0.12, smoothstep(0.34, 0.55, slope)); l = vec4f(1.0, 0.0, smoothstep(9.0, 3.0, wp.y) * step(slope, 0.2), 0.2); }
  let rock = max(c.a, smoothstep(0.30, 0.46, slope + (mid - 0.5) * 0.12)); let sand = l.b * 1.3; var w = vec4f(c.r * 0.95 + 0.06, c.g * 0.95, c.b, rock); if (rock > 0.5) { w.x *= 0.6; w.y *= 0.6; }
  let top = max(max(max(w.x, w.y), max(w.z, w.w)), sand); let q = max(w - top + 0.18, vec4f(0.0)); let r = max(sand - top + 0.18, 0.0); let sum = q.x + q.y + q.z + q.w + r; let grass = q.x / sum;
  var col = (OF_DRYGRASS * q.x + OF_SCRUB * q.y + OF_DIRT * q.z + OF_ROCK * q.w + OF_SAND * r) / sum;
  col = mix(col * vec3f(0.93, 1.10, 1.15), col, sat(rock + l.b)); col = mix(col, vec3f(0.105, 0.11, 0.055), w.y / (w.x + w.y + 0.3) * 0.45); col *= mix(0.80, 1.18, big) * mix(0.9, 1.1, mid); col = mix(vec3f(luma(col)), col, 0.86);
  col = mix(col, col * vec3f(0.72, 0.95, 0.55), l.a * 0.6 * (1.0 - rock)); let wet = smoothstep(1.7, 0.35, wp.y + (mid - 0.5) * 0.7) * step(0.02, l.b + step(wp.y, 0.5)); col *= mix(1.0, 0.42, wet);
  let stand = grass * c.r * (1.0 - wet); return Ground(vec4f(col, sun), vec4f(base.xz * 0.498 + 0.50196, select(mix(0.46, 0.27, wet), 0.5 + 0.5 * stand, stand > 0.02), mix(0.25, 1.0, l.r) * mix(1.0, 0.62, l.g)), 0.0, 0.0);
}
@fragment fn fs(i: VO) -> GOut {
  let gx = dpdx(i.wp); let gy = dpdy(i.wp); let to = frame.cam.xyz - i.wp; let d = length(to); var g = Ground(vec4f(0.0), vec4f(0.0), 0.0, 1.0); if (i.soft.z <= 0.0) { g = ground(i.wp.xz, gx.xz, gy.xz, true); }
  if (g.left > 0.0) { let f = bare(i.wp, gx.xz, gy.xz, i.soft.x, i.soft.y); g.c += f.c * g.left; g.m += f.m * g.left; }
  let q = stuff(g.m); var col = g.c.rgb * mix(vec3f(1.0), strawy(i.soft.x, i.soft.y), sat(q.grass * 2.2) * smoothstep(25.0, 130.0, d) * 0.85); var n = q.n;
  // rock on walls, from the side; blades and crumbs close by
  let steep = rocky(n.y, q.grass, col) * smoothstep(110.0, 80.0, d); var e = vec4f(0.0);
  if (steep > 0.0) {
    let k = smoothstep(-0.12, 0.12, abs(n.x) - abs(n.z)); if (k > 0.0) { e += textureSampleGrad(grainLand, sAniso, i.wp.zy / 6.0, 2, gx.zy / 6.0, gy.zy / 6.0) * k; } if (k < 1.0) { e += textureSampleGrad(grainLand, sAniso, i.wp.xy / 6.0, 2, gx.xy / 6.0, gy.xy / 6.0) * (1.0 - k); }
    col *= mix(1.0, bright(e.z), steep); n = normalize(n + vec3f(e.x - 0.50196, 0.0, 0.50196 - e.y) * 2.0 * steep);
  }
  if (steep < 1.0 && g.fine > 0.0 && d < 18.0) {
    e = textureSampleGrad(grainLand, sAniso, i.wp.xz / 3.0, grainOf(q.grass, col), gx.xz / 3.0, gy.xz / 3.0); let f = g.fine * smoothstep(18.0, 14.0, d) * grainy(q.rough) * (1.0 - steep); col *= mix(1.0, bright(e.z), f); n = normalize(n + vec3f(e.x - 0.50196, 0.0, 0.50196 - e.y) * 2.0 * f * (1.0 - 0.4 * q.grass));
  }
  return groundLight(i.wp, to / d, d, n, col, g.c.a, i.soft.w, 1.0 - g.fine, q.open, q.rough, q.grass, 0.0, vec3f(0.0), i.air, i.pos);
}`;
};

export interface Part { layout: GPUBindGroupLayout; group: GPUBindGroup }
export interface Terrain {
  groundLayout: GPUBindGroupLayout; ground: GPUBindGroup; /** Light way: those of the pictures that the road needs, to draw it and to paint it. */ readonly road: { drawn: Part; painted: Part } | null; heightTex: GPUTexture; farTex: GPUTexture; roadTex: GPUTexture;
  /** Picks the patches for this eye and view; call once per frame before drawing. `sight`: which of them no hill hides. `sharp`: pixels of the picture for each radian, for the light way. */
  select(eye: V3, planes: Float32Array, sight?: Sight | null, sharp?: number): void;
  /** What the light way draws (patches.ts); null in the full way. */ readonly squares: Patches | null;
  draw(p: GPURenderPassEncoder): void;
  /** Light way: a strip of a ring, whose place is bound (rings.ts). */
  paint(p: GPURenderPassEncoder): void;
  /** Steps of depth in the ground; the shader for it is compiled beside the running frames. */
  relief(steps: number): void;
  readonly patches: number;
}

export interface GroundTextures { control: GPUTexture; light: GPUTexture; tilesA: GPUTexture; tilesN: GPUTexture }

export function createTerrain(g: Gpu, land: Land, tex: GroundTextures, viewLayout: GPUBindGroupLayout, look: Surface, split = 2.1, steps = 0, rings: Rings | null = null): Terrain {
  const heightTex = heightPyramid(g, 'height', land.near, NEAR_N), farTex = heightPyramid(g, 'far height', land.far, FAR_N);
  const normalTex = normalMap(g, 'terrain normal', land.near, NEAR_N, NEAR / NEAR_N), farNormal = normalMap(g, 'far normal', land.far, FAR_N, FAR / FAR_N);
  // without compute nobody asks the card how high the road lies over the land, only how far away it is
  const away = new Float32Array(g.gl ? NEAR_N * NEAR_N : 0); for (let i = 0; i < away.length; i++) away[i] = land.road[i * 2]; const roadTex = g.gl ? dataTexture(g, 'road corridor', NEAR_N, NEAR_N, 'r16float', halves(away), 2) : dataTexture(g, 'road corridor', NEAR_N, NEAR_N, 'rg16float', halves(land.road), 4);
  const groundLayout = layout(g, 'ground', GROUND_SLOTS, 1 | 2 | 4);
  const pictures = [heightTex, farTex, normalTex, farNormal, tex.control, tex.light, roadTex, tex.tilesA, tex.tilesN].map((t, i) => ({ binding: i, resource: t.createView(i > 6 ? { dimension: '2d-array' } : {}) })), ground = g.device.createBindGroup({ label: 'ground', layout: groundLayout, entries: pictures });
  /** Some of them, for corners (1) or pixels (2) only: WebGPU lets a stage have sixteen pictures and no more, and in the light way there are others besides these. */
  const part = (label: string, which: [number, number][]): Part => { const l = g.device.createBindGroupLayout({ label, entries: which.map(([i, stage]) => layoutEntry(GROUND_SLOTS[i], i, stage)) }); return { layout: l, group: g.device.createBindGroup({ label, layout: l, entries: which.map(([i]) => pictures[i]) }) }; };
  const drawn = rings && part('ground drawn', [[0, 1], [1, 1], [2, 2], [3, 2], [4, 2], [5, 3], [6, 1]]), painted = rings && part('ground painted', GROUND_SLOTS.map((_, i) => [i, 2])), road = rings && { drawn: part('road drawn', [[5, 3]]), painted: part('road painted', [[4, 2], [5, 2], [7, 2], [8, 2]]) };

  const squares = look.lite ? createPatches(land) : null, module = shader(g, 'terrain', (rings ? DRAW(rings.light) : CODE).replaceAll('SPLIT', split.toFixed(3)));
  const plan = (relief: number): GPURenderPipelineDescriptor => ({
    label: 'terrain', layout: g.device.createPipelineLayout({ bindGroupLayouts: [look.ground, viewLayout, drawn?.layout ?? groundLayout, ...(rings ? [rings.layout] : [])] }), ...look.samples(),
    vertex: { module, entryPoint: 'vs', buffers: [{ arrayStride: 16, stepMode: 'instance', attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] }] },
    fragment: { module, entryPoint: 'fs', targets: look.opaque, constants: rings ? {} : { RELIEF: relief } },
    primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' }, depthStencil: { format: DEPTH, depthCompare: 'greater-equal', depthWriteEnabled: true },
  }); let pipeline = g.device.createRenderPipeline(plan(steps));
  const above = rings && shader(g, 'ring land', rings.painter(PAINT)), strip = above && rings.pipe({ label: 'ring land', layout: g.device.createPipelineLayout({ bindGroupLayouts: [look.ground, rings.strip, painted!.layout] }), vertex: { module: above, entryPoint: 'vs' }, fragment: { module: above, entryPoint: 'fs', targets: rings.targets }, primitive: { topology: 'triangle-strip' } });
  if (squares) {
    const ib = buffer(g, 'square', squareIndex(), U.index), n = FEW * FEW * 6 + FEW * 12; let nb = buffer(g, 'squares', 32768, U.vertex);
    return {
      groundLayout, ground, road, heightTex, farTex, roadTex, squares, get patches() { return squares.count; }, relief() { /* there is no depth in the ground of the light way */ },
      paint(p) { p.setPipeline(strip!.it!); p.setBindGroup(2, painted!.group); p.draw(4); },
      select(eye, planes, sight, sharp = 700) {
        if (sight && !squares.seen) squares.seen = (x, z, size) => { let l = 0; for (let s = LEAF; s < size; s *= 2) l++; const s = LEAF << l; return sight.land(l, Math.floor((x + FAR / 2) / s), Math.floor((z + FAR / 2) / s)); };
        squares.select(eye, planes, sharp / MISSED); const { list: sorted, count } = squares; if (count * 16 > nb.size) { nb.destroy(); nb = buffer(g, 'squares', count * 24 & ~15, U.vertex); }
        if (count) write(g, nb, 0, sorted, count * 16);
      },
      draw(p) { if (!squares.count) return; p.setPipeline(pipeline); p.setBindGroup(2, drawn?.group ?? ground); if (rings) p.setBindGroup(3, rings.group); p.setVertexBuffer(0, nb); p.setIndexBuffer(ib, 'uint16'); p.drawIndexed(n, squares.count); },
    };
  }
  const idx = new Uint16Array(QUADS * QUADS * 6), R = QUADS + 1; let k = 0;
  for (let j = 0; j < QUADS; j++) for (let i = 0; i < QUADS; i++) { const a = j * R + i, b = a + 1, c = a + R, d = c + 1; idx.set((i + j) & 1 ? [a, c, b, b, c, d] : [a, c, d, a, d, b], k); k += 6; }
  const ib = buffer(g, 'patch', idx, U.index), nodes = new Float32Array(MAX_NODES * 4), sorted = new Float32Array(MAX_NODES * 4), nb = buffer(g, 'patches', nodes.byteLength, U.vertex);

  // lowest and highest ground per quadtree cell, from coarse to fine
  const bounds: Float32Array[] = [], n0 = FAR / LEAF;
  for (let l = 0; l <= LEVELS; l++) {
    const n = n0 >> l, b = new Float32Array(n * n * 2);
    if (l === 0) {
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
        const x = i * LEAF - FAR / 2, z = j * LEAF - FAR / 2, near = x >= -NEAR / 2 && z >= -NEAR / 2 && x < NEAR / 2 && z < NEAR / 2, A = near ? land.near : land.far, N = near ? NEAR_N : FAR_N, S = near ? NEAR : FAR;
        const i0 = Math.max(0, Math.floor((x / S + 0.5) * N) - 1), j0 = Math.max(0, Math.floor((z / S + 0.5) * N) - 1), m = near ? LEAF / (NEAR / NEAR_N) + 2 : 3; let lo = 1e9, hi = -1e9;
        for (let q = j0; q < Math.min(N, j0 + m); q++) for (let p = i0; p < Math.min(N, i0 + m); p++) { const h = A[q * N + p]; if (h < lo) lo = h; if (h > hi) hi = h; }
        b[(j * n + i) * 2] = lo - 1.5; b[(j * n + i) * 2 + 1] = hi + 1.5;
      }
    } else for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
      const c = bounds[l - 1], m = n * 2; let lo = 1e9, hi = -1e9;
      for (const [a, d] of [[0, 0], [1, 0], [0, 1], [1, 1]]) { const q = ((j * 2 + d) * m + i * 2 + a) * 2; lo = Math.min(lo, c[q]); hi = Math.max(hi, c[q + 1]); }
      b[(j * n + i) * 2] = lo; b[(j * n + i) * 2 + 1] = hi;
    }
    bounds.push(b);
  }

  let count = 0;
  return {
    groundLayout, ground, road, heightTex, farTex, roadTex, squares, get patches() { return count; },
    relief(n) { if (n === steps || rings) return; steps = n; void g.device.createRenderPipelineAsync(plan(n)).then(p => { if (steps === n) pipeline = p; }, e => console.warn('the ground stays as it is:', String(e))); },
    paint() { /* only the light way paints */ },
    select(eye, planes, sight) {
      count = 0;
      const visit = (l: number, i: number, j: number) => {
        if (sight && !sight.land(l, i, j)) return;
        const size = LEAF << l, x = i * size - FAR / 2, z = j * size - FAR / 2, n = n0 >> l, q = (j * n + i) * 2, lo = bounds[l][q], hi = bounds[l][q + 1];
        if (hi < -14) return;                                     // sea floor nobody can see
        for (let p = 0; p < 24; p += 4) {
          const a = planes[p], b = planes[p + 1], c = planes[p + 2];
          if (a * (a > 0 ? x + size : x) + b * (b > 0 ? hi : lo) + c * (c > 0 ? z + size : z) + planes[p + 3] < 0) return;
        }
        const dx = Math.max(x - eye[0], 0, eye[0] - x - size), dy = Math.max(lo - eye[1], 0, eye[1] - hi), dz = Math.max(z - eye[2], 0, eye[2] - z - size);
        if (l > 0 && dx * dx + dy * dy + dz * dz < (size * split) ** 2) { for (let d = 0; d < 4; d++) visit(l - 1, i * 2 + (d & 1), j * 2 + (d >> 1)); return; }
        if (count < MAX_NODES) { nodes.set([x, z, size, l], count * 4); count++; }
      };
      visit(LEVELS, 0, 0);
      // near patches first, for early depth rejection
      let n = 0; for (let l = 0; l <= LEVELS; l++) for (let i = 0; i < count; i++) if (nodes[i * 4 + 3] === l) for (let k = 0; k < 4; k++) sorted[n++] = nodes[i * 4 + k]; if (count) write(g, nb, 0, sorted, count * 16);
    },
    draw(p) { p.setPipeline(pipeline); p.setBindGroup(2, drawn?.group ?? ground); if (rings) p.setBindGroup(3, rings.group); p.setVertexBuffer(0, nb); p.setIndexBuffer(ib, 'uint16'); p.drawIndexed(idx.length, count); },
  };
}

function heightPyramid(g: Gpu, label: string, h: Float32Array, N: number) {
  const mips = Math.min(8, mipCount(N, N)), t = g.device.createTexture({ label, size: [N, N], format: g.gl ? 'r16uint' : 'r32float', usage: T.sampled | T.copyDst, mipLevelCount: mips });
  for (let m = 0, a = h, n = N; m < mips; m++) {
    const px = g.gl ? new Uint16Array(n * n) : a; if (g.gl) for (let i = 0; i < px.length; i++) px[i] = Math.max(0, (a[i] - DEEP) / RISE + 0.5); g.queue.writeTexture({ texture: t, mipLevel: m }, px.buffer as ArrayBuffer, { offset: px.byteOffset, bytesPerRow: n * px.BYTES_PER_ELEMENT, rowsPerImage: n }, [n, n]);
    const q = n >> 1, b = new Float32Array(q * q); for (let j = 0; j < q; j++) for (let i = 0; i < q; i++) { const k = (j * n + i) * 2; b[j * q + i] = (a[k] + a[k + 1] + a[k + n] + a[k + n + 1]) / 4; }
    a = b; n = q;
  }
  return t;
}

function normalMap(g: Gpu, label: string, h: Float32Array, N: number, cell: number) {
  const px = new Uint8Array(N * N * 4), at = (i: number, j: number) => h[Math.min(N - 1, Math.max(0, j)) * N + Math.min(N - 1, Math.max(0, i))];
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    const x = (at(i - 1, j) - at(i + 1, j)) * 2 + at(i - 1, j - 1) - at(i + 1, j - 1) + at(i - 1, j + 1) - at(i + 1, j + 1), z = (at(i, j - 1) - at(i, j + 1)) * 2 + at(i - 1, j - 1) - at(i - 1, j + 1) + at(i + 1, j - 1) - at(i + 1, j + 1);
    const y = cell * 8, l = 127.5 / Math.sqrt(x * x + y * y + z * z), k = (j * N + i) * 4; px[k] = x * l + 127.5; px[k + 1] = z * l + 127.5; px[k + 2] = 255; px[k + 3] = 255;
  }
  const t = g.device.createTexture({ label, size: [N, N], format: 'rgba8unorm', usage: T.sampled | T.copyDst | T.target, mipLevelCount: mipCount(N, N) });
  g.queue.writeTexture({ texture: t }, px, { bytesPerRow: N * 4, rowsPerImage: N }, [N, N]); generateMips(g, t, 'normal'); const small = g.gl && packerOf(g)(t, true, false, label); if (small) t.destroy(); return small || t;
}
