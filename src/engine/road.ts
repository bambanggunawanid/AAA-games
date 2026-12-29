/** The road: one strip mesh from the track (asphalt, shoulder, and the first metres of land), with its surface shader and tyre marks. */
import { type Gpu, type Slot, U, buffer, layout, shader, write } from './gpu.ts';
import { FRAME, MATHS } from './wgsl/common.ts';
import { DEPTH, DEPTHS, GBUFFER, GROUND } from './wgsl/gbuffer.ts';
import type { Surface } from './surface.ts';
import type { Rings } from './rings.ts';
import type { Terrain } from './terrain.ts';
import type { Land } from './land.ts';
import type { Track } from '../game/types.ts';
import { type V3, clamp, octahedral, v3 } from './math.ts';
import type { Sight } from './sight.ts';

const OUT = [0, 0.12, 0.45, 1.1, 2.2, 3.2, 4.2, 5.2, 6.05, 6.7];      // metres beyond the asphalt edge
const INNER = 4, CHUNK = 32;                                             // strips across each lane, samples per culling chunk
const ACROSS = OUT.length * 2 + INNER * 2 - 1;
/** The light way takes only those of the strips that change the surface: the asphalt is flat to the left and right of its middle, and so is the shoulder. For each corner: whose place it has, and whose normal.
 *  Where two flat pieces meet, at the middle and at the edges of the asphalt, there are two corners in one place, so that light and lane stay flat on both sides. */
const SLIM = [[0, 0], [1, 1], [2, 2], [3, 3], [4, 4], [5, 5], [9, 7], [9, 11], [13, 12], [13, 14], [17, 15], [17, 19], [21, 21], [22, 22], [23, 23], [24, 24], [25, 25], [26, 26]], WIDE = SLIM.length;
/** Its strips, by the corners on both sides; and those that are left far away. */
const STRIPS = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [7, 8], [9, 10], [11, 12], [12, 13], [13, 14], [14, 15], [15, 16], [16, 17]], FAR_STRIPS = [[0, 1], [1, 5], [5, 6], [7, 8], [9, 10], [11, 12], [12, 16], [16, 17]];
/** Its levels: metres between two rows, and which strips. */
const LEVELS: [number, number[][]][] = [[1, STRIPS], [2, STRIPS], [4, STRIPS], [4, FAR_STRIPS], [8, FAR_STRIPS], [16, FAR_STRIPS], [32, FAR_STRIPS]];
/** How many pixels a coarser level may lie beside the finest one, asphalt and paint; the land beside the road three times as much. */
const MISSED = 0.75, /** From this level on they all are cheap. */ CHEAP = 4;

const CODE = /* wgsl */`${FRAME}${MATHS}
struct View { viewProj: mat4x4f, opts: vec4f }
@group(1) @binding(0) var<uniform> view: View;
${GBUFFER}${GROUND}${DEPTHS}
@group(3) @binding(0) var asphaltA: texture_2d<f32>;
@group(3) @binding(1) var asphaltN: texture_2d<f32>;
@group(3) @binding(2) var crackTex: texture_2d<f32>;
struct VI { @location(0) p: vec3f, @location(1) n: vec4f, @location(2) uv: vec2f, @location(3) e: vec2f }
struct VO { @builtin(position) pos: vec4f, @location(0) wp: vec3f, @location(1) prev: vec4f, @location(2) n: vec3f, @location(3) uv: vec2f, @location(4) e: vec2f, @location(5) t: vec3f }
@vertex fn vs(i: VI) -> VO {
  let a = i.n.z * PI; let t = vec3f(sin(a), 0.0, cos(a)); let n = octDecode(i.n.xy);
  return VO(view.viewProj * vec4f(i.p, 1.0), i.p, frame.prevViewProj * vec4f(i.p, 1.0), n, i.uv, i.e, normalize(t - n * dot(n, t)));
}
// a painted stripe as seen through a pixel 'aa' metres wide
fn stripe(d: f32, centre: f32, half: f32, aa: f32) -> f32 { let w = max(aa, 1e-4); return sat((half - abs(d - centre)) / w + 0.5) * min(1.0, 2.0 * half / w); }
@fragment fn fs(i: VO) -> GOut {
  let d = i.uv.x; let s = i.uv.y; let e = i.e.x; let hw = i.e.y; let gx = dpdx(i.wp); let gy = dpdy(i.wp);
  let rawx = dpdx(i.uv); let rawy = dpdy(i.uv); let aa = abs(rawx.x) + abs(rawy.x); let dist = distance(i.wp, frame.cam.xyz);
  let nz = vnoise(vec2f(d * 0.8, s * 0.23)); let nb = fbm2(vec2f(d * 0.35 + 9.0, s * 0.045)); let nf = vnoise(vec2f(d * 7.0, s * 5.0));
  // asphalt, two offset copies to hide the tile
  let ddx = rawx * exp2(frame.wind.w); let ddy = rawy * exp2(frame.wind.w);
  let u1 = i.uv / 3.0; let u2 = vec2f(-u1.x, u1.y) * 0.871 + vec2f(0.37, 0.21);
  let a1 = textureSampleGrad(asphaltA, sAniso, u1, ddx / 3.0, ddy / 3.0); let a2 = textureSampleGrad(asphaltA, sAniso, u2, vec2f(-ddx.x, ddx.y) * 0.2903, vec2f(-ddy.x, ddy.y) * 0.2903);
  let n1 = textureSampleGrad(asphaltN, sAniso, u1, ddx / 3.0, ddy / 3.0).xyz; let n2 = textureSampleGrad(asphaltN, sAniso, u2, vec2f(-ddx.x, ddx.y) * 0.2903, vec2f(-ddy.x, ddy.y) * 0.2903).xyz;
  let m = smoothstep(0.4, 0.6, nz + (a2.a - a1.a) * 0.4); let a = mix(a1, a2, m); var nr = mix(n1, vec3f(1.0 - n2.x, n2.y, n2.z), m);
  var xy = nr.xy * 2.0 - 1.0; var rough = nr.z; var col = a.rgb;
  // age, patches, cracks, sealant, wheel tracks
  let cr = textureSampleGrad(crackTex, sAniso, vec2f(s / 12.0, d / 8.0), vec2f(ddx.y / 12.0, ddx.x / 8.0), vec2f(ddy.y / 12.0, ddy.x / 8.0));
  let worn = smoothstep(0.42, 0.75, nb); let lane = abs(abs(d) - hw * 0.5); let wheel = exp(-sq((lane - 0.72) / 0.27));
  col *= mix(vec3f(1.10, 1.07, 1.02), vec3f(0.80, 0.82, 0.86), smoothstep(0.35, 0.7, fbm2(vec2f(d * 0.12, s * 0.013) + 31.0)));
  col *= 1.0 - 0.10 * wheel + 0.05 * (nf - 0.5); rough = clamp(rough - 0.07 * wheel + 0.05 * worn, 0.3, 0.95);
  let patchy = cr.b * smoothstep(0.55, 0.62, fbm2(vec2f(floor(d / 4.0), floor(s / 23.0)) * 3.7)); col = mix(col, col * 0.62 + 0.004, patchy * 0.8); rough = mix(rough, rough * 0.92, patchy);
  let crack = cr.r * smoothstep(0.35, 0.6, nb + 0.12); col *= 1.0 - 0.78 * crack; xy *= 1.0 - 0.5 * crack; rough = mix(rough, 0.95, crack);
  if (RELIEF > 0 && dist < 12.0) { // the lips of a crack catch the light
    let st = vec2f(s / 12.0, d / 8.0); let gs = vec2f(ddx.y / 12.0, ddx.x / 8.0); let gt = vec2f(ddy.y / 12.0, ddy.x / 8.0); let up = vec2f(textureSampleGrad(crackTex, sAniso, st + vec2f(0.0, 0.00075), gs, gt).r, textureSampleGrad(crackTex, sAniso, st + vec2f(0.0005, 0.0), gs, gt).r) - cr.r;
    xy += up * 1.1 * smoothstep(0.35, 0.6, nb + 0.12) * (1.0 - smoothstep(6.0, 12.0, dist));
  }
  let seal = cr.g * smoothstep(0.42, 0.52, fbm2(vec2f(3.0, s * 0.02))); col = mix(col, vec3f(0.018, 0.0175, 0.017), seal * 0.88); rough = mix(rough, 0.60, seal); xy *= 1.0 - 0.45 * seal;
  col *= 1.0 - 0.22 * cr.a * (0.4 + 0.6 * wheel);
  // paint sits on the stones and wears off where tyres cross it
  let wob = (vnoise(vec2f(s * 0.35, 4.0)) - 0.5) * 0.02; let chips = vnoise(i.uv * vec2f(31.0, 23.0)) * 0.55 + vnoise(i.uv * vec2f(9.0, 2.7) + 7.0) * 0.45;
  let keep = smoothstep(0.24, 0.46, chips + (a.a - 0.5) * 0.35 + 0.17 - 0.16 * worn - 0.5 * crack) ;
  let yellow = stripe(d, -0.105 + wob, 0.05, aa) + stripe(d, 0.105 + wob, 0.05, aa); let white = stripe(abs(d), hw - 0.22 + wob, 0.05, aa);
  let py = yellow * keep; let pw = white * keep;
  col = mix(col, vec3f(0.60, 0.335, 0.028) * mix(0.72, 1.0, chips), py * 0.94); col = mix(col, vec3f(0.60, 0.575, 0.52) * mix(0.72, 1.0, chips), pw * 0.92);
  xy *= 1.0 - 0.55 * (py + pw); rough = mix(rough, 0.55, py + pw);
  let ao = mix(1.0, smoothstep(-0.1, 0.5, a.a), 0.45);
  // edge of the asphalt: crumbled, gravel lies over it, then land
  let ragged = (vnoise(vec2f(s * 1.1, 2.0 * sign(d))) - 0.5) * 0.34 + (vnoise(vec2f(s * 6.3, 5.0 * sign(d))) - 0.5) * 0.12;
  let n0 = normalize(i.n); let b = cross(n0, i.t);
  var n = normalize(n0 * 1.0 + (b * -xy.x + i.t * xy.y) * 0.9);
  if (e < -0.45 || i.uv.x > 1e8) { return gOut(col, ao, n, rough, vec4f(0.0, 0.0, M_STANDARD, 0.0), i.pos, i.prev); }
  let land = smoothstep(0.25, 1.9, e + (fbm2(vec2f(d * 0.9, s * 0.33)) - 0.5) * 2.2 + (nf - 0.5) * 0.3);
  var wp = i.wp; var uv5 = i.uv; var dark = 0.0; var prev = i.prev;
  if (RELIEF > 0 && dist < 14.0) {
    var k = Dip(vec3f(0.0), 0.0, 0.0); let deep = DEEP[5] * smoothstep(-0.05, 0.12, e + ragged * 0.55) * (1.0 - smoothstep(0.25, 0.5, land)) * (1.0 - smoothstep(8.0, 14.0, dist));
    if (deep > 0.001) { k = dip(Skin(5, i.wp, i.uv, -b, i.t, 0.0, lodOf(5, gx, gy)), deep, n0, i.wp); uv5 += vec2f(dot(k.by, -b), dot(k.by, i.t)); } else if (land > 0.5) { k = dipLand(i.wp, n0, dist, e, gx, gy, smoothstep(0.5, 0.75, land)); wp += k.by; }
    dark = k.shadow; prev = beneath(i.wp, n0, k.down);
  }
  let grav = tile(5, uv5, rawx, rawy); let dust = smoothstep(-0.45, 0.0, e + ragged * 0.8) * (0.35 + 0.5 * nf);
  let t = smoothstep(-0.05, 0.05, e + ragged * 0.55 + (grav.a.a - a.a) * 0.10 - 0.02);
  let gravN = normalize(n0 + (b * -(grav.n.x * 2.0 - 1.0) + i.t * (grav.n.y * 2.0 - 1.0)) * 1.0);
  col = mix(mix(col, vec3f(0.24, 0.175, 0.115), dust * 0.45), grav.a.rgb * mix(0.8, 1.05, nz), t); rough = mix(rough, grav.n.z, t); n = normalize(mix(n, gravN, t)); var occ = mix(ao, 0.6 + 0.4 * grav.a.a, t);
  let loose = RELIEF > 0 && t > 0.5; if (!loose) { dark = 0.0; }                    // only the shading model of the land knows shadows between stones
  if (land > 0.004) {
    let c = cover(wp, n0, dist, e, gx, gy); let k = smoothstep(0.0, 1.0, land * 1.3 - 0.15 + (0.5 - grav.a.a) * 0.3);
    col = mix(col, c.albedo, k); n = normalize(mix(n, c.n, k)); rough = mix(rough, c.rough, k); occ = mix(occ, c.ao, k);
    return gOut(col, occ, n, rough, vec4f(dark, c.trans * k, select(M_STANDARD, M_FIELD, k > 0.5 || loose), 0.0), i.pos, prev);
  }
  return gOut(col, occ, n, rough, vec4f(dark, 0.0, select(M_STANDARD, M_FIELD, loose), 0.0), i.pos, prev);
}`;

/** What the painter of the rings leaves out of all this (rings.ts): lines, which are always drawn, and close to the lens cracks, sealant, patches and stains; there the finest ring would not be sharp enough for them. */
const PAINT: [string, string][] = [
  ['@fragment fn fs(i: VO) -> GOut {', '@fragment fn fs(i: VO) -> GOut {\n  here = i.wp;'],
  // the outermost strip dives under the land, which from above one would not know
  ['let land = smoothstep(', 'if (e > 5.7) { discard; } let land = smoothstep('], ['let dist = distance(i.wp, frame.cam.xyz);', 'let dist = 100.0;'],
  ['vec2f(ddy.y / 12.0, ddy.x / 8.0));\n', 'vec2f(ddy.y / 12.0, ddy.x / 8.0)) * view.more.x;\n'], ['let py = yellow * keep; let pw = white * keep;', 'let py = 0.0; let pw = 0.0;'],
];
/** The road in the light way: the ring, the grain of the stones, and on top whatever has to be sharp. What changes slowly comes from the corners. */
const DRAW = (light: string, maps: string) => /* wgsl */`${FRAME}${MATHS}
struct View { viewProj: mat4x4f, opts: vec4f }
@group(1) @binding(0) var<uniform> view: View;
${maps}${light}
struct VI { @location(0) p: vec3f, @location(1) n: vec4f, @location(2) uv: vec2f, @location(3) e: vec2f }
struct VO { @builtin(position) pos: vec4f, @location(0) wp: vec3f, @location(1) n: vec4f, @location(2) t: vec3f, @location(3) at: vec4f, @location(4) age: vec4f, @location(5) air: vec4f, @location(6) sky: vec4f, @location(7) soft: vec2f }
// n: also the blurred shade of the trees. at: d, s, metres beyond the asphalt, half its width. age: wear, sealant, patches, openness to the sky. sky: what a flat road mirrors, and how the painter's hand shook
@vertex fn vs(i: VI) -> VO {
  let a = i.n.z * PI; let t = vec3f(sin(a), 0.0, cos(a)); let n = octDecode(i.n.xy); let d = i.uv.x; let s = i.uv.y; let v = normalize(frame.cam.xyz - i.p); let r = reflect(-v, n); let l = textureSampleLevel(lightTex, sLinear, i.p.xz / NEAR + 0.5, 0.0);
  let age = vec4f(fbm2(vec2f(d * 0.35 + 9.0, s * 0.045)), smoothstep(0.42, 0.52, fbm2(vec2f(3.0, s * 0.02))), smoothstep(0.55, 0.62, fbm2(vec2f(floor(d / 4.0), floor(s / 23.0)) * 3.7)), mix(0.25, 1.0, l.r) * mix(1.0, 0.62, l.g));
  return VO(view.viewProj * vec4f(i.p, 1.0), i.p, vec4f(n, 1.0 - 0.8 * l.g), normalize(t - n * dot(n, t)), vec4f(i.uv, i.e), age, airOf(i.p), vec4f(z_skyRadiance(normalize(vec3f(r.x, max(r.y, 0.02), r.z))), (vnoise(vec2f(s * 0.35, 4.0)) - 0.5) * 0.02), vec2f(fbm2(i.p.xz / 90.0), fbm2(i.p.xz / 13.0 + 40.0)));
}
${CODE.slice(CODE.indexOf('// a painted stripe'), CODE.indexOf('@fragment'))}
@fragment fn fs(i: VO) -> GOut {
  let d = i.at.x; let e = i.at.z; let hw = i.at.w; let gx = dpdx(i.wp); let gy = dpdy(i.wp); let ux = dpdx(i.at.xy); let uy = dpdy(i.at.xy); let aa = abs(ux.x) + abs(uy.x); let to = frame.cam.xyz - i.wp; let far = length(to); let v = to / far;
  // on the asphalt the first picture is enough: the road is flat, and what it is made of is known
  let verge = e > -0.45; let g = ground(i.wp.xz, gx.xz, gy.xz, verge); var col = g.c.rgb; var sun = g.c.a; let n0 = normalize(i.n.xyz); var n = n0; var rough = 0.67; var open = i.age.w; var grass = 0.0; let hard = 1.0 - smoothstep(0.6, 2.2, e);
  if (g.left > 0.0) { // no ring has it (yet)
    col += mix(OF_ASPHALT * 0.92, mix(OF_GRAVEL, OF_DRYGRASS, smoothstep(0.6, 1.9, e)) * 0.95, smoothstep(-0.1, 0.1, e)) * g.left; if (BAKED) { sun += g.left; } else { sun += textureSampleLevel(zSunvis, sLinear, i.wp.xz / NEAR + 0.5, 0.0).r * i.n.w * g.left; }
  }
  if (verge) { let q = stuff(g.m + vec4f(n0.xz * 0.498 + 0.50196, 0.44, open) * g.left); n = q.n; rough = q.rough; open = q.open; grass = q.grass; col *= mix(vec3f(1.0), strawy(i.soft.x, i.soft.y), sat(grass * 2.2) * smoothstep(25.0, 130.0, far) * 0.85); }
  var bump = vec2f(0.0); var stones = 0.0; let b = cross(n0, i.t);
  if (far < 18.0) {
    let f = smoothstep(18.0, 14.0, far); var q = vec4f(0.0);
    if (e < 0.0) { // either of the two copies that the painter mixes, or one would see the tile come again
      let two = i.age.x > 0.48; let k = select(vec2f(1.0, 1.0), vec2f(-0.871, 0.871), two) / 3.0; q = textureSampleGrad(grainRoad, sAniso, i.at.xy * k + select(vec2f(0.0), vec2f(0.37, 0.21), two), ux * k, uy * k); if (two) { q.x = 1.0039 - q.x; } rough = mix(rough, q.w, f);
    }
    else if (hard > 0.5) { q = textureSampleGrad(grainLand, sAniso, i.at.xy / 2.0, 3, ux / 2.0, uy / 2.0); } else { q = textureSampleGrad(grainLand, sAniso, i.wp.xz / 3.0, grainOf(grass, col), gx.xz / 3.0, gy.xz / 3.0); }
    let shine = bright(q.z); stones = (shine - 1.0) * f; col *= 1.0 + stones; bump = (q.xy - 0.50196) * 2.0 * f; if (hard <= 0.5) { n = normalize(n + vec3f(bump.x, 0.0, -bump.y) * (1.0 - 0.4 * grass)); bump = vec2f(0.0); }
  }
  if (e < 0.1) {
    // wheel tracks, patches, cracks, sealant and stains as the painter has them farther away
    let lane = abs(abs(d) - hw * 0.5); let wheel = exp(-sq((lane - 0.72) / 0.27)); rough = clamp(rough - 0.07 * wheel + 0.05 * smoothstep(0.42, 0.75, i.age.x), 0.3, 0.95); var crack = 0.0;
    if (g.fine > 0.0) {
      let k = vec2f(1.0 / 12.0, 1.0 / 8.0); let cr = textureSampleGrad(crackTex, sAniso, i.at.yx * k, ux.yx * k, uy.yx * k) * g.fine * smoothstep(0.1, -0.05, e);
      let patchy = cr.b * i.age.z; col = mix(col, col * 0.62 + 0.004, patchy * 0.8); rough *= 1.0 - 0.08 * patchy; crack = cr.r * smoothstep(0.35, 0.6, i.age.x + 0.12); col *= 1.0 - 0.78 * crack; rough = mix(rough, 0.95, crack);
      let seal = cr.g * i.age.y; col = mix(col, vec3f(0.018, 0.0175, 0.017), seal * 0.88); rough = mix(rough, 0.60, seal); bump *= (1.0 - 0.5 * crack) * (1.0 - 0.45 * seal); col *= 1.0 - 0.22 * cr.a * (0.4 + 0.6 * wheel);
    }
    // lines, sharp at every distance. Paint sits on the stones and wears off where tyres cross it
    let side = hw - 0.22; if (min(abs(d), abs(abs(d) - side)) < 0.17 + aa) {
      let yellow = stripe(d, -0.105 + i.sky.w, 0.05, aa) + stripe(d, 0.105 + i.sky.w, 0.05, aa); let white = stripe(abs(d), side + i.sky.w, 0.05, aa);
      let chips = vnoise(i.at.xy * vec2f(31.0, 23.0)) * 0.55 + vnoise(i.at.xy * vec2f(9.0, 2.7) + 7.0) * 0.45; let keep = smoothstep(0.24, 0.46, chips + stones * 0.06 + 0.17 - 0.16 * smoothstep(0.42, 0.75, i.age.x) - 0.5 * crack); let py = yellow * keep; let pw = white * keep;
      col = mix(col, vec3f(0.60, 0.335, 0.028) * mix(0.72, 1.0, chips), py * 0.94); col = mix(col, vec3f(0.60, 0.575, 0.52) * mix(0.72, 1.0, chips), pw * 0.92); bump *= 1.0 - 0.55 * (py + pw); rough = mix(rough, 0.55, py + pw);
    }
  }
  n = normalize(n + (b * -bump.x + i.t * bump.y) * 0.9); var sky = i.sky.rgb;
  // against the light every stone mirrors another piece of the sky
  if (far < 18.0 && dot(frame.sun.xyz, v) < -0.2 && hard > 0.0) { let r = reflect(-v, n); sky = mix(sky, z_skyRadiance(normalize(vec3f(r.x, max(r.y, 0.02), r.z))) * sat(1.0 + 1.2 * dot(r, n)), smoothstep(18.0, 14.0, far)); }
  return groundLight(i.wp, v, far, n, col, sun, i.n.w, 1.0 - g.fine, open, rough, grass, hard, sky, i.air, i.pos);
}`;

const MARKS = /* wgsl */`${FRAME}${MATHS}
struct View { viewProj: mat4x4f, opts: vec4f }
@group(1) @binding(0) var<uniform> view: View;
struct VO { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) k: f32 }
@vertex fn vs(@location(0) p: vec3f, @location(1) a: vec3f) -> VO { var c = view.viewProj * vec4f(p, 1.0); c.z *= 1.0004; return VO(c, a.xy, a.z); }
@fragment fn fs(i: VO) -> @location(0) vec4f {
  let edge = 1.0 - smoothstep(0.55, 1.0, abs(i.uv.x)); let grain = 0.45 + 0.55 * vnoise(vec2f(i.uv.x * 9.0, i.uv.y * 3.0)) * vnoise(vec2f(i.uv.x * 23.0, i.uv.y * 31.0)) * 1.8;
  return vec4f(0.012, 0.0115, 0.011, sat(i.k * edge * grain));
}`;

/** A piece of the road, 32 m long: its middle and size, its box, and for each level where its triangles are and by how many metres it lies beside the finest one. */
export interface Piece { /** Metres of the road. */ from: number; to: number; c: V3; r: number; box: number[]; first: number[]; count: number[]; miss: number[] }
export interface Road {
  /** `eye` and `sharp` (pixels for each radian): pieces far away take a coarser level, in the light way. Without them everything is drawn in full. */
  draw(p: GPURenderPassEncoder, planes: Float32Array, sight?: Sight | null, eye?: V3, sharp?: number): void;
  /** Light way: what of the road lies in this strip of a ring, whose place is bound (rings.ts). Metres. */
  paint(p: GPURenderPassEncoder, x0: number, z0: number, x1: number, z1: number): void;
  readonly pieces: readonly Piece[];
  /** Dark urethane trail under a sliding wheel; `id` keeps the strip of one wheel together. Call with strength 0 to end a strip. */
  mark(id: string, at: V3, right: V3, strength: number): void;
  drawMarks(p: GPURenderPassEncoder): void;
  clearMarks(): void;
  /** As for the terrain. */
  relief(steps: number): void;
}

export function createRoad(g: Gpu, track: Track, land: Land, tex: { asphaltA: GPUTexture; asphaltN: GPUTexture; cracks: GPUTexture }, look: Surface, viewLayout: GPUBindGroupLayout, groundLayout: GPUBindGroupLayout, steps = 0, rings: Rings | null = null, maps: Terrain['road'] = null): Road {
  const n = track.data.count, c = track.data.cols, pos = new Float32Array(n * ACROSS * 3), meta = new Float32Array(n * ACROSS * 4), yaw = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const a = Math.max(0, i - 1), b = Math.min(n - 1, i + 1), dx = c.x[b] - c.x[a], dz = c.z[b] - c.z[a], l = Math.hypot(dx, dz) || 1, tx = dx / l, tz = dz / l, bridge = (c.flags[i] & 4) !== 0; yaw[i] = Math.atan2(tx, tz);
    const put = (k: number, d: number, e: number, hw: number) => {
      const x = c.x[i] - tz * d, z = c.z[i] + tx * d, plane = c.y[i] - d * Math.tan(c.bank[i]); let y = plane;
      if (e > 0) {
        if (bridge) y = plane - Math.min(e, 1) * 0.25;
        else { const shoulder = plane - Math.min(e, 6) * 0.05; y = e <= 2.2 ? shoulder : Math.max(land.height(x, z), e < 6 ? land.raw(x, z) + 0.02 : -1e9) - (e > 6.1 ? 0.55 : 0); }
      }
      const q = i * ACROSS + k; pos.set([x, y, z], q * 3); meta.set([d, i * track.data.step, e, hw], q * 4);
    };
    const hl = c.hwl[i], hr = c.hwr[i], lim = (e: number) => (bridge ? Math.min(e, 0.35 + e * 0.01) : e); let k = 0;
    for (let o = OUT.length - 1; o >= 0; o--) put(k++, -hl - lim(OUT[o]), lim(OUT[o]), hl);
    for (let m = 1; m < INNER * 2; m++) { const f = m / INNER - 1, h = f < 0 ? hl : hr; put(k++, f * h, -(1 - Math.abs(f)) * h, h); }
    for (let o = 0; o < OUT.length; o++) put(k++, hr + lim(OUT[o]), lim(OUT[o]), hr);
  }
  const VS = 36, P = (i: number, k: number): V3 => { const q = (i * ACROSS + k) * 3; return [pos[q], pos[q + 1], pos[q + 2]]; }, own = look.lite ? SLIM : Array.from({ length: ACROSS }, (_, k) => [k, k]), W = own.length, out = new ArrayBuffer(n * W * VS), dst = new DataView(out);
  for (let i = 0; i < n; i++) for (let w = 0; w < W; w++) {
    const [k, face] = own[w], q = (i * W + w) * VS, along = v3.sub(P(Math.min(n - 1, i + 1), face), P(Math.max(0, i - 1), face)), across = v3.sub(P(i, Math.min(ACROSS - 1, face + 1)), P(i, Math.max(0, face - 1)));
    let nn = v3.norm(v3.cross(across, along)); if (nn[1] < 0) nn = v3.mul(nn, -1);
    P(i, k).forEach((x, a) => dst.setFloat32(q + a * 4, x, true));
    [...octahedral(nn), yaw[i] / Math.PI, 0].forEach((x, a) => dst.setInt16(q + 12 + a * 2, Math.round(x * 32767), true));
    for (let a = 0; a < 4; a++) dst.setFloat32(q + 20 + a * 4, meta[(i * ACROSS + k) * 4 + a], true);
    if (look.lite && face === 12) { dst.setFloat32(q + 28, -c.hwl[i], true); dst.setFloat32(q + 32, c.hwl[i], true); }                         // the left lane has its own width up to the middle
  }
  const { idx, chunks } = look.lite ? slimRoad(n, pos, meta) : fullRoad(n, P); for (const ch of chunks) { ch.from *= track.data.step; ch.to *= track.data.step; }
  const vbuf = buffer(g, 'road', new Uint8Array(out), U.vertex), ibuf = buffer(g, 'road index', new Uint32Array(idx), U.index);
  const surface = layout(g, 'road', ['tex', 'tex', 'tex'] as Slot[]), group = g.device.createBindGroup({ label: 'road', layout: surface, entries: [tex.asphaltA, tex.asphaltN, tex.cracks].map((t, i) => ({ binding: i, resource: t.createView() })) });
  const corners: GPUVertexBufferLayout = { arrayStride: VS, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'snorm16x4' }, { shaderLocation: 2, offset: 20, format: 'float32x2' }, { shaderLocation: 3, offset: 28, format: 'float32x2' }] };
  const module = shader(g, 'road', rings ? DRAW(rings.light, GROUND.slice(0, GROUND.indexOf('struct Cover'))) : CODE), plan = (relief: number): GPURenderPipelineDescriptor => ({
    label: 'road', layout: g.device.createPipelineLayout({ bindGroupLayouts: [look.ground, viewLayout, maps?.drawn.layout ?? groundLayout, rings?.layout ?? surface] }), ...look.samples(), vertex: { module, entryPoint: 'vs', buffers: [corners] },
    fragment: { module, entryPoint: 'fs', targets: look.opaque, constants: rings ? {} : { RELIEF: relief } }, primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: DEPTH, depthCompare: 'greater-equal', depthWriteEnabled: true },
  }); let pipeline = g.device.createRenderPipeline(plan(steps));
  const above = rings && shader(g, 'ring road', rings.painter(CODE, PAINT)), strip = above && rings.pipe({ label: 'ring road', layout: g.device.createPipelineLayout({ bindGroupLayouts: [look.ground, rings.strip, maps!.painted.layout, surface] }), vertex: { module: above, entryPoint: 'vs', buffers: [corners] }, fragment: { module: above, entryPoint: 'fs', targets: rings.targets, constants: { RELIEF: 0 } }, primitive: { topology: 'triangle-list', cullMode: 'none' } });

  // tyre marks: a ring of quads that darken the albedo
  const MAX = 6000, STRIDE = 24, mdata = new Float32Array(MAX * 6 * 6), mbuf = buffer(g, 'marks', mdata.byteLength, U.vertex), last = new Map<string, { l: V3; r: V3; s: number; at: V3; k: number }>(); let head = 0, full = false, lo = Infinity, hi = -1;
  const mm = shader(g, 'marks', look.lite ? MARKS.replace('vec4f(0.012, 0.0115, 0.011,', 'vec4f(0.16, 0.155, 0.15,') : MARKS), mp = g.device.createRenderPipeline({
    label: 'marks', layout: g.device.createPipelineLayout({ bindGroupLayouts: [look.ground, viewLayout] }), ...look.samples(),
    vertex: { module: mm, entryPoint: 'vs', buffers: [{ arrayStride: STRIDE, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' }] }] },
    fragment: { module: mm, entryPoint: 'fs', targets: look.opaque.map(({ format }, i) => (i ? { format, writeMask: 0 } : { format, writeMask: 7, blend: { color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'zero', dstFactor: 'one' } } })) },
    primitive: { topology: 'triangle-list' }, depthStencil: { format: DEPTH, depthCompare: 'greater-equal', depthWriteEnabled: false },
  });
  const inside = (ch: Piece, pl: Float32Array) => { for (let p = 0; p < 24; p += 4) if (pl[p] * ch.c[0] + pl[p + 1] * ch.c[1] + pl[p + 2] * ch.c[2] + pl[p + 3] < -ch.r) return false; return true; };
  return {
    pieces: chunks,
    draw(p, planes, sight, eye, sharp = 700) {
      p.setPipeline(pipeline); if (maps) p.setBindGroup(2, maps.drawn.group); p.setBindGroup(3, rings?.group ?? group); p.setVertexBuffer(0, vbuf); p.setIndexBuffer(ibuf, 'uint32');
      let a = -1, b = -1, gap = 0, was = 0; const flush = () => { if (a >= 0) p.drawIndexed(b - a, 1, a); a = -1; };
      // one or two pieces that nobody sees between others cost less than another draw. And far away a piece goes on at the level of the one before it, though a coarser one would do: some triangles more, but one call instead of many
      for (const ch of chunks) if (inside(ch, planes) && (!sight || sight.road(ch.from, ch.to))) { let l = eye ? levelOf(ch, eye, sharp) : 0; if (a >= 0 && was >= CHEAP && l > was) l = was; const at = ch.first[l]; if (at !== b && !(gap && l === was)) flush(); was = l; if (a < 0) a = at; b = at + ch.count[l]; gap = 0; } else if (++gap > 2) flush();
      flush();
    },
    paint(p, x0, z0, x1, z1) {
      let a = -1, b = -1, first = true; const flush = () => { if (a < 0) return; if (first) { p.setPipeline(strip!.it!); p.setBindGroup(2, maps!.painted.group); p.setBindGroup(3, group); p.setVertexBuffer(0, vbuf); p.setIndexBuffer(ibuf, 'uint32'); first = false; } p.drawIndexed(b - a, 1, a); a = -1; };
      for (const { c, r, first: [f], count: [many] } of chunks) if (c[0] + r > x0 && c[0] - r < x1 && c[2] + r > z0 && c[2] - r < z1) { if (f !== b) flush(); if (a < 0) a = f; b = f + many; } else flush();
      flush();
    },
    mark(id, at, right, strength) {
      const prev = last.get(id), k = clamp(strength, 0, 1); if (k <= 0.02) { last.delete(id); return; }
      if (prev && v3.len(v3.sub(at, prev.at)) < 0.12) return;
      const w = 0.026, l = v3.mad(at, right, -w), r = v3.mad(at, right, w), s = (prev?.s ?? 0) + (prev ? v3.len(v3.sub(at, prev.at)) : 0);
      if (prev && v3.len(v3.sub(at, prev.at)) < 3) {
        const v = [[prev.l, -1, prev.s, prev.k], [prev.r, 1, prev.s, prev.k], [l, -1, s, k], [prev.r, 1, prev.s, prev.k], [r, 1, s, k], [l, -1, s, k]] as [V3, number, number, number][];
        v.forEach(([q, u, t, a], i) => mdata.set([q[0], q[1] + 0.004, q[2], u, t, a * 0.75], head * 36 + i * 6)); lo = Math.min(lo, head); hi = Math.max(hi, head); head++; if (head >= MAX) { head = 0; full = true; }
      }
      last.set(id, { l, r, s, at: [...at], k });
    },
    relief(n) { if (n === steps || rings) return; steps = n; void g.device.createRenderPipelineAsync(plan(n)).then(p => { if (steps === n) pipeline = p; }, e => console.warn('the road stays as it is:', String(e))); },
    drawMarks(p) {
      if (hi >= lo) { write(g, mbuf, lo * 144, mdata.subarray(lo * 36, (hi + 1) * 36)); lo = Infinity; hi = -1; }
      const count = full ? MAX : head; if (!count) return; p.setPipeline(mp); p.setVertexBuffer(0, mbuf); p.draw(count * 6);
    },
    clearMarks() { head = 0; full = false; last.clear(); mdata.fill(0); },
  };
}

function fullRoad(n: number, P: (i: number, k: number) => V3): { idx: number[]; chunks: Piece[] } {
  const idx: number[] = [], chunks: Piece[] = [];
  for (let i0 = 0; i0 < n - 1; i0 += CHUNK) {
    const first = idx.length, i1 = Math.min(n - 1, i0 + CHUNK);
    for (let i = i0; i < i1; i++) for (let k = 0; k < ACROSS - 1; k++) { const a = i * ACROSS + k, b = a + 1, d = a + ACROSS, e = d + 1; idx.push(a, b, d, b, e, d); }
    const mid = P((i0 + i1) >> 1, ACROSS >> 1); chunks.push({ from: i0, to: i1, first: [first], count: [idx.length - first], c: mid, r: CHUNK / 2 + 14, box: [], miss: [0] });
  } return { idx, chunks };
}
/** The coarsest level that lies nowhere farther beside the finest one than the eye can tell. */
export function levelOf({ box, miss }: Piece, eye: ArrayLike<number>, sharp: number): number {
  if (miss.length < 2) return 0; const x = Math.max(box[0] - eye[0], 0, eye[0] - box[3]), y = Math.max(box[1] - eye[1], 0, eye[1] - box[4]), z = Math.max(box[2] - eye[2], 0, eye[2] - box[5]), may = Math.sqrt(x * x + y * y + z * z) * MISSED / sharp; let l = miss.length - 1; while (l && miss[l] > may) l--; return l;
}
/** The road of the light way, all levels one after the other. `pos`, `meta`: corners of the full mesh. */
export function slimRoad(n: number, pos: Float32Array, meta: Float32Array): { idx: number[]; chunks: Piece[] } {
  const idx: number[] = [], chunks: Piece[] = [], quad = (a: number, b: number, d: number, e: number) => { idx.push(a, b, d, b, e, d); };
  /** How far corner k of row i lies beside the straight line between the same corners of rows r0 and r1. */
  const beside = (i: number, k: number, r0: number, r1: number): number => { const f = (i - r0) / (r1 - r0), a = (r0 * ACROSS + k) * 3, b = (r1 * ACROSS + k) * 3, q = (i * ACROSS + k) * 3, x = pos[a] * (1 - f) + pos[b] * f - pos[q], y = pos[a + 1] * (1 - f) + pos[b + 1] * f - pos[q + 1], z = pos[a + 2] * (1 - f) + pos[b + 2] * f - pos[q + 2]; return Math.sqrt(x * x + y * y + z * z); };
  for (let i0 = 0; i0 < n - 1; i0 += CHUNK) {
    const i1 = Math.min(n - 1, i0 + CHUNK), box = [1e9, 1e9, 1e9, -1e9, -1e9, -1e9]; for (let q = i0 * ACROSS * 3; q < (i1 + 1) * ACROSS * 3; q++) { const a = q % 3, v = pos[q]; if (v < box[a]) box[a] = v; if (v > box[a + 3]) box[a + 3] = v; }
    // what the land beside the road loses when only every other strip is left of it
    let side = 0; for (let i = i0; i <= i1; i++) for (const [k, a, b] of [[2, 1, 5], [3, 1, 5], [4, 1, 5], [22, 21, 25], [23, 21, 25], [24, 21, 25]]) { const o = i * ACROSS, d = (q: number) => meta[(o + q) * 4], f = (d(k) - d(a)) / (d(b) - d(a) || 1); side = Math.max(side, Math.abs(pos[(o + a) * 3 + 1] * (1 - f) + pos[(o + b) * 3 + 1] * f - pos[(o + k) * 3 + 1])); }
    const miss = LEVELS.map(([step, strips]) => { let road = 0, land = strips === STRIPS ? 0 : side; for (let r = i0; r < i1; r += step) { const e = Math.min(i1, r + step); for (let i = r + 1; i < e; i++) { for (const k of [5, 9, 13, 17, 21]) road = Math.max(road, beside(i, k, r, e)); for (const k of [1, 3, 23, 25]) land = Math.max(land, beside(i, k, r, e)); } } return Math.max(road, land / 3); });
    for (let l = 1; l < miss.length; l++) miss[l] = Math.max(miss[l], miss[l - 1]); chunks.push({ from: i0, to: i1, c: [0, 1, 2].map(a => (box[a] + box[a + 3]) / 2) as V3, r: Math.hypot(box[3] - box[0], box[4] - box[1], box[5] - box[2]) / 2, box, first: [], count: [], miss });
  }
  LEVELS.forEach(([step, strips], l) => chunks.forEach((ch, m) => {
    const i0 = m * CHUNK, i1 = Math.min(n - 1, i0 + CHUNK), all = strips === STRIPS || step >= i1 - i0; ch.first[l] = idx.length;
    for (let r = i0; r < i1; r += step) {
      const e = Math.min(i1, r + step), A = r * WIDE, B = e * WIDE; if (all) { for (const [a, b] of STRIPS) quad(A + a, A + b, B + a, B + b); continue; }
      // the rows at both ends keep all their corners, because the next piece may have them: there a strip is a fan
      for (const [a, b] of strips) { const near = r === i0 ? b - a : 1, far = e === i1 ? b - a : 1; if (near === 1 && far === 1) quad(A + a, A + b, B + a, B + b); else if (near > 1) { for (let k = a; k < b; k++) idx.push(A + k, A + k + 1, B + a); idx.push(A + b, B + b, B + a); } else { for (let k = a; k < b; k++) idx.push(A + b, B + k + 1, B + k); idx.push(A + a, A + b, B + a); } }
    } ch.count[l] = idx.length - ch.first[l];
  })); return { idx, chunks };
}
