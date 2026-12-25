/** The lighting pass: sun with soft shadows, sky and ground light, reflections, air. Also the precomputed sky panorama. */
import { FRAME, MATHS, POSITION, SKY } from './common.ts';
import { MODEL } from './gbuffer.ts';
import { EVENING, SHADOW_LENGTH } from '../evening.ts';
import { HEIGHT } from '../terrain.ts';

const MODELS = Object.entries(MODEL).map(([k, v]) => `const M_${k.toUpperCase()} = ${v}.0;`).join(' ');

/** Shadow lookups for the lighting pass, water, particles and the volume pass. Needs shadowMap, sShadow. */
export const SHADOW = /* wgsl */`
fn cascadeOf(d: f32) -> i32 { return select(select(select(select(4, 3, d < frame.splits.w), 2, d < frame.splits.z), 1, d < frame.splits.y), 0, d < frame.splits.x); }
fn shadowPos(c: i32, p: vec3f) -> vec3f { let q = frame.shadow[c] * vec4f(p, 1.0); return vec3f(q.xy * vec2f(0.5, -0.5) + 0.5, q.z); }
fn shadowTap(c: i32, p: vec3f) -> f32 { let q = shadowPos(c, p); return textureSampleCompareLevel(shadowMap, sShadow, q.xy, c, q.z - 0.15 / frame.misc.x); }
`;

export const BRDF = /* wgsl */`
fn ggx(nh: f32, a: f32) -> f32 { let k = nh * nh * (a * a - 1.0) + 1.0; return a * a / (PI * k * k + 1e-7); }
fn smith(nl: f32, nv: f32, a: f32) -> f32 { let k = a * a; return 0.5 / (nl * sqrt(nv * nv * (1.0 - k) + k) + nv * sqrt(nl * nl * (1.0 - k) + k) + 1e-5); }
fn schlick(f0: vec3f, c: f32) -> vec3f { let k = pow(sat(1.0 - c), 5.0); return f0 + (max(vec3f(1.0) , f0) - f0) * k; }
fn envBrdf(f0: vec3f, rough: f32, nv: f32) -> vec3f {
  let r = rough * vec4f(-1.0, -0.0275, -0.572, 0.022) + vec4f(1.0, 0.0425, 1.04, -0.04); let a = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y; let ab = vec2f(-1.04, 1.04) * a + r.zw;
  return f0 * ab.x + ab.y;
}
// rough diffuse (Fujii's form of Oren-Nayar), times nl
fn orenNayar(nl: f32, nv: f32, lv: f32, sigma: f32) -> f32 { let s = lv - nl * nv; let t = select(1.0, max(nl, nv), s > 0.0); let a = 1.0 / (1.0 + 0.2877934 * sigma); return nl * (a + a * sigma * s / max(t, 1e-3)); }
`;

/** Light that a surface sends to the eye: the sun (or the moon), sky and ground around it, reflections. Needs `reflected(dir, rough)`. */
export const SHADE = /* wgsl */`
struct Lit { n: vec3f, v: vec3f, albedo: vec3f, rough: f32, metal: f32, trans: f32, model: f32, vis: f32, ao: f32, aoSun: f32, around: vec3f, open: f32 }   // around: sky and bounced light, open: share of the sky in view
fn shade(q: Lit) -> vec3f {
  let n = q.n; let v = q.v; let albedo = q.albedo; let rough = q.rough; let metal = q.metal; let trans = q.trans; let model = q.model; let vis = q.vis; let ao = q.ao; let aoSun = q.aoSun;
  let S = frame.sun.xyz; let E = frame.sunE.rgb; let nl0 = dot(n, S); let nl = sat(nl0); let nv = clamp(dot(n, v), 0.03, 1.0); let h = normalize(S + v); let nh = sat(dot(n, h)); let vh = sat(dot(v, h));
  let f0 = mix(vec3f(0.04), albedo, metal); let diffCol = albedo * (1.0 - metal);
  var diffuse = vec3f(0.0); var spec = vec3f(0.0); var ambN = n; let a = rough * rough;
  if (model == M_FOLIAGE || model == M_GRASS) {
    // thin leaves: part of the light goes through and comes out yellower
    let wrap = select(0.35, 0.55, model == M_GRASS); let front = sat((nl0 + wrap) / (1.0 + wrap)) ; let back = sat((-nl0 + 0.45) / 1.45); let through = pow(sat(dot(-v, S)), 5.0);
    let glow = pow(albedo, vec3f(0.74, 0.78, 0.94)) * select(vec3f(1.12, 1.05, 0.62), vec3f(1.06, 0.98, 0.76), model == M_GRASS);
    diffuse = E * vis * aoSun * (albedo * front * (1.0 - 0.35 * trans) + glow * trans * (0.34 * back + 0.95 * through)) / PI * 1.15;
    spec = E * vis * nl * ggx(nh, a) * smith(nl, nv, a) * schlick(vec3f(0.035), vh) * 0.5;
  } else if (model == M_FIELD) {
    // straw land: countless upright stems catch a low sun that flat ground would only graze
    let stems = 0.52 * sqrt(max(0.0, 1.0 - sq(dot(vec3f(0.0, 1.0, 0.0), S)))); let lv = dot(S, v); let k = trans; let flat_ = orenNayar(nl, nv, lv, 0.7);
    let through = pow(sat(-lv), 4.0) * 0.55 * k; diffuse = E * vis * aoSun * (albedo * mix(flat_, max(flat_, stems * (0.72 + 0.28 * lv) * smoothstep(-0.35, 0.12, nl0)), k) + pow(albedo, vec3f(0.8, 0.85, 1.0)) * through) / PI;
    spec = E * vis * nl * ggx(nh, a) * smith(nl, nv, a) * schlick(vec3f(0.03), vh) * (1.0 - 0.8 * k);
  } else if (model == M_SKIN) {
    let w = vec3f(0.34, 0.14, 0.07); let sc = sat3((vec3f(nl0) + w) / (1.0 + w)); diffuse = E * mix(vec3f(vis), pow(vec3f(vis), vec3f(0.65, 1.0, 1.1)), 0.7) * diffCol * sc * sc / PI * 1.05;
    spec = E * vis * nl * (ggx(nh, a) * smith(nl, nv, a) * 0.75 + ggx(nh, a * 0.5) * smith(nl, nv, a * 0.5) * 0.25) * schlick(vec3f(0.028), vh);
  } else if (model == M_CLOTH) {
    let w = 0.18; let sheen = pow(1.0 - nv, 3.0) * 0.10; let thru = sat(-nl0) * 0.10 + pow(sat(dot(-v, S)), 6.0) * 0.12;
    diffuse = E * vis * (diffCol * (sat((nl0 + w) / (1.0 + w)) * (1.0 - 0.3 * sheen) + thru) + sheen * nl) / PI;
    spec = E * vis * nl * ggx(nh, max(a, 0.4)) * smith(nl, nv, max(a, 0.4)) * schlick(vec3f(0.03), vh) * 0.6;
  } else {
    diffuse = E * vis * diffCol * orenNayar(nl, nv, dot(S, v), 0.75 * sat(rough * 1.4 - 0.3)) / PI;
    // a sun half a degree wide softens the sharpest highlights
    let as_ = max(a, 0.012); spec = E * vis * nl * ggx(nh, as_) * smith(nl, nv, as_) * schlick(f0, vh) * mix(1.0, select(${EVENING.gloss.toFixed(3)}, 1.0, frame.night.x > 0.5), smoothstep(0.7, 0.95, n.y));
    if (model == M_PAINT) { spec += E * vis * nl * ggx(nh, 0.008) * smith(nl, nv, 0.05) * schlick(vec3f(0.04), vh); }
  }
  let aoC = max(vec3f(ao), ((ao * (2.0404 * albedo - 0.3324) + (-4.7951 * albedo + 0.6417)) * ao + (2.7552 * albedo + 0.6903)) * ao);
  var amb = diffCol * q.around * aoC; if (model == M_FOLIAGE || model == M_GRASS) { amb += albedo * shIrradiance(-n) * trans * 0.45 * ao; }
  if (model == M_SKIN) { amb *= vec3f(1.06, 0.98, 0.95); }
  let r = reflect(-v, n); let so = sat(pow(nv + ao, exp2(-16.0 * a - 1.0)) - 1.0 + ao) * mix(0.3, 1.0, q.open); let horizon = sat(1.0 + 1.2 * dot(r, n)) ;
  var env = reflected(r, rough) * envBrdf(select(f0, vec3f(0.035), model == M_FOLIAGE || model == M_GRASS || model == M_FIELD), rough, nv) * so * horizon * select(1.0, 0.45, model == M_FOLIAGE || model == M_GRASS || model == M_FIELD || model == M_CLOTH);
  if (model == M_PAINT) { let fc = schlick(vec3f(0.04), nv); env += reflected(r, 0.03) * fc * so; amb *= 1.0 - fc.x; }
  return diffuse + spec + amb + env;
}
`;

/** Where the full way puts in whether a lamp is seen from here. */
const SEES = 'let seen = 1.0;';
/** Lamps, headlights, fires and explosions: the nearest ones, without shadows of their own. */
export const LAMPS = /* wgsl */`
fn lampLight(p: vec3f, n: vec3f, v: vec3f, albedo: vec3f, rough: f32, metal: f32, trans: f32) -> vec3f {
  var o = vec3f(0.0); var near = vec3f(0.0); var sum = 0.0; let count = i32(frame.night.y);
  for (var i = 0; i < count; i++) {
    let a = frame.lamps[i * 3]; let to = a.xyz - p; let d2 = dot(to, to); let r2 = a.w * a.w; if (d2 >= r2) { continue; }
    let c = frame.lamps[i * 3 + 1]; let b = frame.lamps[i * 3 + 2]; let l = to / sqrt(d2 + 1e-6); let turned = dot(-l, b.xyz);
    // a beam with a soft edge, and the little that every housing spills to the sides; none of it burns whoever wears the lamp
    let k0 = sq(1.0 - sq(d2 / r2)) / (d2 + 1.0) * (sq(smoothstep(c.w, b.w, turned)) + select(0.0, 0.022 * smoothstep(-0.35, 0.8, turned) * min(1.0, d2 * 0.3), c.w > -1.0)); if (k0 < 2e-5) { continue; }
    let nl = dot(n, l); let through = trans * 0.45 * sat(0.5 - nl); let h = normalize(l + v); let r = max(rough, 0.12); let e = r * r; let nh = sat(dot(n, h)); let g = nh * nh * (e * e - 1.0) + 1.0;
    // whoever stands right before a head lamp or carries a burning jet would burn out next to the dark road; eyes get used to that, so there is a soft ceiling, at what the picture shows: it opens up twice as far on a dark road.
    // Not for lamps on posts that shine down on the road, but well for whatever moves (its reach comes with a minus): a drone, or the lamp on the head of somebody who falls.
    // It holds for the lamp and not for what arrives, or whoever stands close by would be equally bright all over, up to a hard edge. Only the ground, which every lamp brushes at a slant, keeps what arrives, so that the road far ahead stays as bright as it is.
    // And once more for all of them together, because rivals come in threes
    let wrapped = sat((nl + 0.12) / 1.12) + through; let soft = c.w <= -1.0 || b.y > -0.5 || a.w < 0.0; let part = mix(1.0, wrapped, smoothstep(0.75, 0.97, n.y)); let e0 = max(c.r, max(c.g, c.b)) * k0 * part * frame.lens.w; let over = max(e0 - 2.5, 0.0); let e1 = min(e0, 2.5) + over / (1.0 + 0.4 * over); let k = k0 * select(1.0, e1 / max(e0, 1e-3), soft);
    ${SEES}
    let add = seen * c.rgb * k * (albedo * (1.0 - metal) * wrapped + mix(vec3f(0.04), albedo, metal) * sat(nl) * e * e / (g * g * (0.3 + 0.7 * r) * 1.3 + 1e-4)) / PI;
    if (soft) { near += add; sum += seen * e1 * wrapped / max(part, 1e-3); } else { o += add; }
  }
  return o + near * min(1.0, 4.5 / max(sum, 1e-3));
}
`;

/** Shadows of the first lamps in the list, from the last layer of the shadow map: whole for one lamp, in four parts for more. Softer the farther the thing that throws it. */
export const SPOTS = /* wgsl */`
fn lampSeen(i: i32, p: vec3f, n: vec3f, l: vec3f, noise: vec2f) -> f32 {
  let s = frame.spot[i]; if (s.x <= 0.0) { return 1.0; }
  let parts = select(1.0, 2.0, LAMP_SHADOWS > 1); let size = f32(textureDimensions(shadowMap).x) / parts; let far = abs(frame.lamps[i * 3].w); let w0 = (frame.spotView[i] * vec4f(p, 1.0)).w; if (w0 < s.w) { return 1.0; }
  let texel = 2.0 * s.y * w0 / size; let q = frame.spotView[i] * vec4f(p + n * texel * (1.0 + 1.5 * (1.0 - sat(dot(n, l)))) + l * texel, 1.0); let c = q.xy / q.w; let edge = max(abs(c.x), abs(c.y)); if (edge > 0.99) { return 1.0; }
  let k = far / (far - s.w); let d = q.w - texel * 0.8 - 0.012; let uv = c * vec2f(0.5, -0.5) + 0.5; let corner = vec2f(f32(i & 1), f32(i >> 1)) * (parts - 1.0); let a = noise.x * 6.2832; let rot = mat2x2f(cos(a), sin(a), -sin(a), cos(a)); let perMetre = 0.5 / (s.y * q.w);
  var sum = 0.0; var hits = 0.0; let widest = min(s.z * 6.0, 0.3) + texel;
  for (var j = 0; j < 6; j++) { let o = uv + rot * DISC[j * 2] * widest * perMetre * (0.5 + 0.7 * noise.y); let z = textureLoad(shadowMap, vec2i((clamp(o, vec2f(0.001), vec2f(0.999)) + corner) * size), LAMP_LAYER, 0); let b = s.w / max(1.0 - z / k, 1e-6); if (b < d) { sum += b; hits += 1.0; } }
  if (hits == 0.0) { return 1.0; } let blocker = sum / hits; let soft = clamp(s.z * (d - blocker) / blocker, texel * 1.1, 0.35) * perMetre; let z = k * (1.0 - s.w / d); var seen = 0.0;
  for (var j = 0; j < 12; j++) { let o = clamp(uv + rot * DISC[j] * soft, vec2f(0.75 / size), vec2f(1.0 - 0.75 / size)); seen += textureSampleCompareLevel(shadowMap, sShadow, (o + corner) / parts, LAMP_LAYER, z); }
  return mix(1.0, seen / 12.0, s.x * smoothstep(0.99, 0.88, edge) * smoothstep(frame.splits.y * 1.95, frame.splits.y * 1.5, distance(p, frame.cam.xyz)));
}
`;

/** Follows a ray through the depth of the picture and gives what the last picture shows where it lands; a: how sure that is. `depth`: name of the depth texture,
 *  `last`: the picture before; `moved`: where the hit was then (uv, hit in the world as `w`); `faces`: test whether the hit thing turns its visible side to the ray. */
export const TRACE = (depth: string, moved: string, faces = '') => /* wgsl */`${moved === SEEN ? `
fn past(w: vec3f) -> vec2f { let q = frame.prevViewProj * vec4f(w, 1.0); return q.xy / max(q.w, 1e-4) * vec2f(0.5, -0.5) + 0.5; }
fn blueAt(p: vec2f) -> f32 { let o = vec2u(u32(frame.lens.z) * 47u, u32(frame.lens.z) * 29u); return textureLoad(blueNoise, vec2i((vec2u(p) + o) & vec2u(127u)), 0).g; }` : ''}
fn traced(p: vec3f, r: vec3f, reach: f32, rough: f32, noise: f32, steps: i32) -> vec4f {
  let a = frame.viewProj * vec4f(p, 1.0); let b = frame.viewProj * vec4f(r, 0.0); var len = reach; if (b.w < 0.0) { len = min(len, (a.w - 0.12) / -b.w); } if (len <= 0.02 || a.w <= 0.1) { return vec4f(0.0); }
  let e = a + b * len; let s0 = vec3f(a.xy / a.w * vec2f(0.5, -0.5) + 0.5, a.z / a.w); var d = vec3f(e.xy / e.w * vec2f(0.5, -0.5) + 0.5, e.z / e.w) - s0;
  let k = max((step(vec2f(0.0), d.xy) - s0.xy) / select(d.xy, vec2f(1e-6), abs(d.xy) < vec2f(1e-6)), vec2f(0.0)); d *= min(1.0, min(k.x, k.y)); let px = length(d.xy * frame.res.xy); if (px < 2.0) { return vec4f(0.0); }
  // depth is near plane / distance, which runs straight in the picture; steps grow along the ray
  let n = clamp(i32(px * 0.6), 2, steps); var t0 = 0.0; var t1 = 1.0; var z0 = a.w; var hit = false; var lost = 0.0; var before = 0.0;
  for (var i = 0; i < n; i++) {
    let t = min(max(pow((f32(i) + 0.25 + 0.75 * noise) / f32(n), 1.6), (f32(i) + 1.0) * 1.4 / px), 1.0); let s = s0 + d * t; let z = frame.cam.w / max(s.z, 1e-7); let there = frame.cam.w / max(textureLoad(${depth}, vec2i(s.xy * frame.res.xy), 0), 1e-7);
    if (there < z * 0.9995 - 0.004) {
      if (there > min(z, z0) - (0.25 + 0.025 * z)) { t1 = t; hit = true; break; }
      // behind something: when the picture opens up again, what stands next to it fills the gap
      if (before > 0.0 && there > before * 1.12 + 0.25) { t0 = t; t1 = t; hit = true; lost = 1.0; break; } before = there;
    } else { before = 0.0; } t0 = t; z0 = z;
  }
  if (!hit) { return vec4f(0.0); }
  for (var i = 0; i < 5; i++) { let t = (t0 + t1) * 0.5; let s = s0 + d * t; if (textureLoad(${depth}, vec2i(s.xy * frame.res.xy), 0) > s.z) { t1 = t; } else { t0 = t; } }
  let s = s0 + d * t1; let z = frame.cam.w / max(s.z, 1e-7); let stored = textureLoad(${depth}, vec2i(s.xy * frame.res.xy), 0); let there = frame.cam.w / max(stored, 1e-7); let q = frame.invViewProj * vec4f(s.xy * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), max(stored, 1e-7), 1.0); let w = q.xyz / q.w;
  let uv = s.xy; var sure = max(1.0 - smoothstep(0.15 + 0.012 * z, 0.35 + 0.035 * z, z - there), lost * 0.85); ${faces}
  let was = ${moved}; let rim = min(min(uv, 1.0 - uv), min(was, 1.0 - was)); sure *= smoothstep(0.0, 0.12, min(rim.x, rim.y)); if (sure <= 0.0) { return vec4f(0.0); }
  let wide = min(rough * rough * 0.8 * distance(w, p) / z / frame.lens.y * 0.5, 0.05); var c = textureSampleLevel(last, sLinear, was, 0.0).rgb; c *= min(1.0, 12.0 / max(luma(c), 1e-3));
  if (wide * frame.res.y > 0.7) { let turn = noise * 6.2832; for (var j = 0; j < 5; j++) { let an = turn + f32(j) * 2.399963; let o = vec2f(cos(an) * frame.res.y * frame.res.z, sin(an)) * wide * sqrt((f32(j) + 0.7) / 5.0); let m = textureSampleLevel(last, sLinear, was + o, 0.0).rgb; c += m * min(1.0, 12.0 / max(luma(m), 1e-3)); } c /= 6.0; }
  return vec4f(c, sure);
}
`;
/** For what is drawn over the finished surfaces, whose motion is not known: as if everything stood still. */
export const SEEN = 'past(w)';

/** Whether the hills let the sun reach a point `above` the ground. sunvis knows that for the ground alone, so the ray of the sun is followed on, down to where it meets the land:
 *  what lies there in the sun has it all along the ray. `land`: height of the ground at q, `size`: metres across the map, `mip` of sunvis. */
export const HILL_SUN = (steps: number, land: string, size: string, mip: string) => /* wgsl */`
fn hillSun(p: vec3f, above: f32) -> f32 {
  let below = textureSampleLevel(sunvisTex, sLinear, p.xz / ${size} + 0.5, ${mip}).r; if (above < 0.5 || below > 0.99) { return below; }              // where the ground is lit, everything above it is
  let on = -normalize(frame.sun.xz) * min(above, 14.0) * ${SHADOW_LENGTH} / ${steps}.0; let drop = min(above, 14.0) / ${steps}.0; var x = p.xz; var gap = above;
  for (var i = 1; i <= ${steps}; i++) { let q = p.xz + on * f32(i); let now = p.y - drop * f32(i) - ${land}; if (now <= 0.0) { x = mix(x, q, gap / (gap - now)); gap = 0.0; break; } x = q; gap = now; }
  // a ray that does not come down stands high above the land, where hills hardly ever reach; so do balloons and the bridge
  return max(below, mix(textureSampleLevel(sunvisTex, sLinear, x / ${size} + 0.5, ${mip}).r, 1.0, max(smoothstep(2.0, 12.0, gap), smoothstep(14.0, 40.0, above))));
}
`;

/** What stands in the sky: the sun, or at night the moon in the same place and the stars, and how clouds are lit. */
export const HEAVEN = /* wgsl */`
fn sunDisc(dir: vec3f) -> vec3f {
  let S = frame.sun.xyz; let c = dot(dir, S);
  if (frame.night.x < 0.5) { return frame.sunE.rgb * (smoothstep(0.999955, 0.999975, c) * ${EVENING.disc.toFixed(1)} + pow(sat(c), 2600.0) * ${EVENING.ring.toFixed(3)} + pow(sat(c), 180.0) * ${EVENING.aureole.toFixed(3)}); }
  // the moon a little larger than life, with its dark seas
  let r = normalize(cross(vec3f(0.0, 1.0, 0.0), S)); let u = cross(S, r); let q = vec2f(dot(dir, r), dot(dir, u)) / 0.0125; let l = length(q); let edge = max(frame.lens.y * 160.0 * frame.res.w, 0.02);
  let seas = smoothstep(0.42, 0.68, vnoise(q * 1.7 + 4.2) * 0.6 + vnoise(q * 4.1 + 9.0) * 0.4); let face = (1.0 - smoothstep(1.0 - edge, 1.0 + edge, l)) * step(0.0, c) * (0.80 - 0.34 * seas) * (0.75 + 0.25 * sqrt(max(0.0, 1.0 - l * l)));
  return vec3f(1.0, 0.97, 0.88) * face * 3.2 + vec3f(0.55, 0.68, 0.95) * (pow(sat(c), 1400.0) * 0.16 + pow(sat(c), 90.0) * 0.045 + pow(sat(c), 9.0) * 0.010);
}
fn stars(dir: vec3f) -> vec3f {
  if (frame.night.x < 0.5 || dir.y < 0.0) { return vec3f(0.0); }
  // one star or none in each cell of a cube around the eye
  let a = abs(dir); var uv = dir.yz / a.x; var side = 1.0 + step(0.0, dir.x); if (a.y > a.x && a.y > a.z) { uv = dir.xz / a.y; side = 3.0; } else if (a.z > a.x) { uv = dir.xy / a.z; side = 4.0 + step(0.0, dir.z); }
  let px = frame.lens.y * 2.0 * frame.res.w; var o = vec3f(0.0);
  for (var k = 0; k < 2; k++) {
    let n = select(46.0, 120.0, k == 1); let g = uv * n + side * 71.0; let i = floor(g); let h = hash22(i + 0.5); let m = hash21(i * 1.7 + 3.1); let at = (h * 0.7 + 0.15 - fract(g)) / n; let d = length(at) / max(px * 0.75, 0.0007);
    // few bright ones, many faint ones, as counted in the real sky
    let there = select(0.045, 0.07, k == 1); if (m > there) { continue; } let bright = min(pow(m / there, -0.67) * select(0.17, 0.045, k == 1), 2.2); let blink = 0.78 + 0.22 * sin(frame.sun.w * (2.0 + 5.0 * h.x) + h.y * 40.0); o += mix(vec3f(1.0, 0.86, 0.70), vec3f(0.72, 0.84, 1.0), h.x) * bright * blink * exp(-d * d * 1.6);
  }
  let band = normalize(vec3f(0.42, 0.55, -0.72)); let w = dot(dir, band); let milk = exp(-w * w * 26.0) * (0.35 + 0.9 * vnoise(dir.xz * 9.0 + dir.y * 5.0) * vnoise(dir.xy * 21.0 + 7.0));
  return (o * 0.55 + vec3f(0.040, 0.046, 0.066) * milk) * smoothstep(0.0, 0.22, dir.y);
}
fn clouds(dir: vec3f, sky: vec3f, k: vec3f) -> vec3f {
  let cs = dot(dir, frame.sun.xyz); let halo = 0.55 + 2.4 * pow(sat(cs), 9.0) + 0.35 * sat(-cs);
  let lit = mix(frame.sunE.rgb, vec3f(luma(frame.sunE.rgb)), select(${EVENING.clouds.toFixed(3)}, 0.28, frame.night.x > 0.5)) * k.r * halo * 0.46 + frame.sh[0].rgb * k.g * 1.55; let far = exp(-max(0.0, 0.10 - dir.y) * 16.0);
  return mix(sky, mix(airLight(dir), lit, 0.35 + 0.65 * far), k.b);
}
`;

export const LIGHT = /* wgsl */`${FRAME}${MATHS}
@group(1) @binding(0) var gAlbedo: texture_2d<f32>;
@group(1) @binding(1) var gNormal: texture_2d<f32>;
@group(1) @binding(2) var gMat: texture_2d<f32>;
@group(1) @binding(3) var gDepth: texture_depth_2d;
@group(1) @binding(4) var shadowMap: texture_depth_2d_array;
@group(1) @binding(5) var sShadow: sampler_comparison;
@group(1) @binding(6) var skyLut: texture_2d<f32>;
@group(1) @binding(7) var cloudTex: texture_2d<f32>;
@group(1) @binding(8) var skyPano: texture_2d<f32>;
@group(1) @binding(9) var aoTex: texture_2d<f32>;
@group(1) @binding(10) var volTex: texture_2d<f32>;
@group(1) @binding(11) var sunvisTex: texture_2d<f32>;
@group(1) @binding(12) var lightTex: texture_2d<f32>;
@group(1) @binding(13) var heightTex: texture_2d<f32>;
@group(1) @binding(14) var gVel: texture_2d<f32>;
@group(1) @binding(15) var last: texture_2d<f32>;
const NEAR = 4096.0; const NEAR_N = 2048.0; const FAR = 32768.0; const FAR_N = 1024.0;
override SOFT = true; override CONTACT = true; override BOUNCE = 0; override MIRROR = 0; override LAMP_SHADOWS = 0; const LAMP_LAYER = 4;
${MODELS}
${POSITION}${SKY}${SHADOW}${BRDF}${HEIGHT.replace(/fn hFar[\s\S]*?\n\}\n/, '')}${TRACE('gDepth', 'uv - textureLoad(gVel, vec2i(uv * frame.res.xy), 0).xy', 'sure *= sat(0.2 - dot(octDecode(textureLoad(gNormal, vec2i(uv * frame.res.xy), 0).xy * 2.0 - 1.0), r) * 6.0);')}

fn panoUv(d: vec3f) -> vec2f { return vec2f(atan2(d.x, -d.z) / (2.0 * PI) + 0.5, acos(clamp(d.y, -1.0, 1.0)) / PI); }
var<private> found: vec4f;                                          // what the search in the picture found for this pixel
fn reflected(d: vec3f, rough: f32) -> vec3f { let sky = textureSampleLevel(skyPano, sAniso, panoUv(d), sqrt(rough) * 6.5).rgb; if (MIRROR > 0) { return mix(sky, found.rgb, found.a); } return sky; }
${HILL_SUN(8, 'textureLoad(heightTex, vec2i(clamp((q / NEAR + 0.5) * NEAR_N, vec2f(0.0), vec2f(NEAR_N - 1.0))), 0).r', 'NEAR', '0.0')}${SHADE}${LAMPS.replace('metal: f32, trans: f32) -> vec3f {', 'metal: f32, trans: f32, noise: vec2f) -> vec3f {').replace(SEES, 'var seen = 1.0; if (i < LAMP_SHADOWS && nl > -0.12 - through) { seen = lampSeen(i, p, n, l, noise); }')}${SPOTS}
${HEAVEN}
const DISC = array<vec2f, 12>(vec2f(0.0, 0.2041), vec2f(-0.3536, 0.0), vec2f(0.0, -0.4564), vec2f(0.5401, 0.0), vec2f(0.4330, 0.4330), vec2f(-0.4787, 0.4787), vec2f(-0.5204, -0.5204), vec2f(0.5590, -0.5590),
  vec2f(0.3221, 0.7776), vec2f(-0.8162, 0.3381), vec2f(-0.3536, -0.8536), vec2f(0.8847, -0.3665));
fn sunShadow(p: vec3f, n: vec3f, d: f32, noise: vec2f) -> f32 {
  let c = cascadeOf(d * (1.0 + 0.12 * (noise.y - 0.5))); if (c > 3) { return 1.0; }
  let texel = frame.texel[c]; let nl = sat(dot(n, frame.sun.xyz)); let q = shadowPos(c, p + n * texel * (0.9 + 1.8 * (1.0 - nl)) + frame.sun.xyz * texel * 0.5);
  if (any(q.xy < vec2f(0.0)) || any(q.xy > vec2f(1.0))) { return 1.0; }
  let size = f32(textureDimensions(shadowMap).x); let uvPerMetre = 1.0 / (texel * size); let a = noise.x * 6.2832; let rot = mat2x2f(cos(a), sin(a), -sin(a), cos(a));
  // How far away is what blocks the sun? The half shadow grows with it. The probes start at the point itself and spread out, and
  // only what lies inside the cone of the sun's disc counts: an arm close by blocks a finger's width, an oak across the road half a metre.
  let range = frame.misc.x; var radius = texel * 1.4; var bias = texel * 0.9;                  // metres between the near and far side of a shadow box
  if (SOFT) {
    let widest = clamp(0.55, texel * 2.0, 1.6); var sum = 0.0; var cnt = 0.0; var hits = 0.0; var closest = 1e3;
    for (var i = 0; i < 9; i++) {
      let e = f32(i) / 8.0; let off = e * e * widest * (0.8 + 0.4 * noise.y); let an = f32(i) * 2.399963; let tap = rot * vec2f(cos(an), sin(an)) * off;
      let gap = (q.z - textureLoad(shadowMap, vec2i(clamp(q.xy + tap * uvPerMetre, vec2f(0.0), vec2f(0.9999)) * size), c, 0)) * range;
      if (gap > texel * 1.5) { hits += 1.0; if (off < gap * 0.02 + texel * 1.5) { sum += gap; cnt += 1.0; closest = min(closest, gap); } }
    }
    if (hits == 0.0) { return 1.0; }
    // a wide filter on slanting ground must not take the ground itself for a blocker
    if (cnt > 0.0) { radius = clamp(sum / cnt * 0.016, texel * 1.2, 1.4); bias += 0.08 * closest; }
  }
  var s = 0.0; for (var i = 0; i < 12; i++) { s += textureSampleCompareLevel(shadowMap, sShadow, q.xy + rot * DISC[i] * radius * uvPerMetre, c, q.z - bias / range); }
  return s / 12.0;
}
// short march through the depth buffer: grounds feet, wheels and stones
fn contact(p: vec3f, n: vec3f, d: f32, noise: f32) -> f32 {
  if (d > 60.0) { return 1.0; }
  let len = 0.05 + 0.022 * d; let base = p + n * (0.004 + 0.0012 * d); var occ = 0.0;
  // how much farther the next pixel lies on this surface: seen at a flat angle that is a lot, and a low sun runs along it so closely that the surface would shade itself
  let nv = clamp(dot(n, normalize(frame.cam.xyz - p)), 0.04, 1.0); let least = 0.003 + 0.0006 * d + d * frame.lens.y * frame.res.w * 1.5 * sqrt(1.0 - nv * nv) / nv;
  for (var i = 0; i < 8; i++) {
    let q = base + frame.sun.xyz * len * (f32(i) + noise) / 8.0; let c = frame.viewProj * vec4f(q, 1.0); let uv = c.xy / c.w * vec2f(0.5, -0.5) + 0.5; if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { break; }
    let zs = viewDist(textureLoad(gDepth, vec2i(uv * frame.res.xy), 0)); let dz = c.w - zs; if (dz > least && dz < len * 0.7 + 0.03) { occ = 1.0 - f32(i) / 9.0; break; }
  }
  return 1.0 - occ * smoothstep(60.0, 35.0, d);
}
// light that bounces between things (rgb) and occlusion (a), at half size
fn aroundAt(uv: vec2f, depth: f32) -> vec4f {
  let size = vec2f(textureDimensions(aoTex)); let t = uv * size - 0.5; let i = floor(t); let f = t - i; let z = viewDist(depth); var sum = vec4f(0.0); var w = 0.0; let u = u32(frame.lens.z); let at = vec2i(i32(u & 1u), i32((u >> 1u) & 1u));
  for (var k = 0; k < 4; k++) {
    let o = vec2f(f32(k & 1), f32(k >> 1)); let c = vec2i(clamp(i + o, vec2f(0.0), size - 1.0)); let zc = viewDist(textureLoad(gDepth, min(c * 2 + at, vec2i(frame.res.xy) - 1), 0)); let b = mix(1.0 - f, f, o); let q = b.x * b.y * (1.0 / (0.02 + abs(zc - z) / z)) + 1e-5; sum += textureLoad(aoTex, c, 0) * q; w += q;
  }
  return sum / w;
}
fn aoAt(uv: vec2f, depth: f32) -> f32 {
  let size = vec2f(textureDimensions(aoTex)); let t = uv * size - 0.5; let i = floor(t); let f = t - i; let z = viewDist(depth); var sum = 0.0; var w = 0.0;
  for (var k = 0; k < 4; k++) {
    let o = vec2f(f32(k & 1), f32(k >> 1)); let c = clamp(i + o, vec2f(0.0), size - 1.0); let s = textureLoad(aoTex, vec2i(c), 0).rg; let b = mix(1.0 - f, f, o); let q = b.x * b.y * (1.0 / (0.02 + abs(s.g - z) / z)) + 1e-5; sum += s.r * q; w += q;
  }
  return sum / w;
}
// shadows of the clouds lie on the far hills only, so that the light on the road never changes
fn cloudShade(p: vec2f, d: f32) -> f32 {
  let far = smoothstep(700.0, 2600.0, d); if (far <= 0.0) { return 1.0; }
  return 1.0 - 0.74 * far * smoothstep(0.47, 0.63, fbm2(p / vec2f(2600.0, 1900.0) + 3.1) + 0.10 * (vnoise(p / 260.0) - 0.5));
}

@fragment fn fs(i: FS) -> @location(0) vec4f {
  let px = vec2i(i.pos.xy); let depth = textureLoad(gDepth, px, 0); let dir = viewRay(i.uv); let vol = textureSampleLevel(volTex, sLinear, i.uv, 0.0);
  if (depth == 0.0) { return vec4f(skyBehind(dir) * vol.a + vol.rgb, 1.0); }
  let p = worldAt(i.uv, depth); let d = viewDist(depth); let v = normalize(frame.cam.xyz - p); let noise = blue(vec2u(px));
  let g0 = textureLoad(gAlbedo, px, 0); let g1 = textureLoad(gNormal, px, 0); let g2 = textureLoad(gMat, px, 0);
  let albedo = g0.rgb; let n = octDecode(g1.xy * 2.0 - 1.0); let rough = max(g1.z, 0.05); let model = floor(g2.b * 8.0 + 0.001); let trans = g2.g; let metal = select(g2.r, 0.0, model == M_FIELD);
  let S = frame.sun.xyz; let nl0 = dot(n, S);

  // big shadows of the hills come baked, for the ground below; a point in the air looks along the sun ray down to it
  let near = isNear(p.xz); var above = 0.0; if (near) { above = max(p.y - hNear(p.xz, 0), 0.0); }
  let uvN = p.xz / NEAR + 0.5; var baked = 1.0; if (near) { baked = hillSun(p, above); }
  let land = textureSampleLevel(lightTex, sLinear, p.xz / NEAR + 0.5, 0.0); let open = select(1.0, mix(land.r, 1.0, sat(above / 14.0)), near);
  var vis = baked;
  if (vis > 0.01 && (nl0 > -0.6 || trans > 0.0 || model == M_CLOTH)) {            // cloth lets light through, so its far side has to know what stands before the sun
    if (d < frame.splits.w) { vis *= mix(sunShadow(p, select(n, S, model == M_FOLIAGE || model == M_GRASS), d, noise), 1.0 - 0.8 * select(0.0, land.g, near && above < 3.0), smoothstep(frame.splits.w * 0.85, frame.splits.w, d)); }
    else if (near) { vis *= 1.0 - 0.8 * land.g * sat(1.0 - above / 6.0); }
    if (CONTACT && vis > 0.05 && model != M_GRASS && model != M_FOLIAGE) { vis *= contact(p, n, d, noise.x); }
  }
  vis *= cloudShade(p.xz, d); if (model == M_FIELD) { vis *= 1.0 - g2.r; }       // soil and stones keep their own small shadows where others keep how metallic they are
  var near_ = vec4f(0.0); if (BOUNCE > 0) { near_ = aroundAt(i.uv, depth); } else { near_.a = aoAt(i.uv, depth); }
  let ssao = near_.a; let ao = min(g0.a, 1.0) * ssao; let aoSun = mix(1.0, g0.a, 0.35);

  // sky, and warm light from the sunlit land below
  let bounceVis = mix(0.35, 1.0, textureSampleLevel(sunvisTex, sLinear, uvN, 4.0).r) * (1.0 - 0.45 * land.g * f32(near)); let sky = shIrradiance(n) * mix(0.25, 1.0, open) * mix(1.0, 0.62, land.g * f32(near) * sat(1.0 - above / 9.0));
  let bounce = frame.ground.rgb * bounceVis * (0.5 - 0.5 * n.y * 0.9);
  found = vec4f(0.0);
  if (MIRROR > 0 && frame.lens.z >= 1.0) {
    let coat = model == M_PAINT; let nv = sat(dot(n, v)); let dull = select(rough, 0.06, coat); let most = 0.40 + 0.30 * sq(sq(1.0 - nv)); let much = (1.0 - smoothstep(most - 0.12, most, dull)) * smoothstep(170.0, 120.0, d) * select(1.0, 0.0, model == M_FOLIAGE || model == M_GRASS || model == M_CLOTH);
    if (much > 0.01) {
      let e = dull * dull * 0.5; let r = normalize(reflect(-v, n) + (vec3f(noise, fract(noise.x + noise.y * 1.7)) - 0.5) * e); found = traced(p + n * (0.012 + 0.0015 * d), r, 45.0 + d, dull, noise.y, MIRROR); found.a *= much * smoothstep(-0.02, 0.06, dot(r, n));
    }
  }
  var c = shade(Lit(n, v, albedo, rough, metal, trans, model, vis, ao, aoSun, sky + bounce, open)) + lampLight(p, n, v, albedo, rough, metal, trans, noise) * max(ao, 0.35) + albedo * g2.a * 16.0 * frame.night.z;
  // stronger than in nature, but no surface may give back all it gets, or the light would feed itself
  if (BOUNCE > 0) { c += min(albedo * 1.6, vec3f(0.92)) * (1.0 - metal) * max(near_.rgb * mix(0.5, 1.0, g0.a), (sky + bounce) * ao * -0.4); }

  // air between here and the eye
  let t = airExtinction(frame.cam.y, p.y, d); c = c * t + airLight(dir) * (1.0 - t);
  return vec4f(c * vol.a + vol.rgb, 1.0);
}
// vnoise that repeats after n cells in x, for patterns that go once around the horizon
fn ring(p: vec2f, n: f32) -> f32 {
  let i = floor(p); let f = p - i; let u = f * f * (3.0 - 2.0 * f); let a = i.x - n * floor(i.x / n); let b = i.x + 1.0 - n * floor((i.x + 1.0) / n);
  return mix(mix(hash21(vec2f(a, i.y)), hash21(vec2f(b, i.y)), u.x), mix(hash21(vec2f(a, i.y + 1.0)), hash21(vec2f(b, i.y + 1.0)), u.x), u.y);
}
// The painted clouds, with frayed edges and small billows that a panorama has no pixels for: sunlight, sky light, cover.
fn cloudAt(dir: vec3f) -> vec3f {
  if (dir.y < -0.01) { return vec3f(0.0); }
  let uv = cloudUv(dir); if (textureSampleLevel(cloudTex, sLinear, uv, 4.0).b < 0.004) { return vec3f(0.0); }
  let q = vec2f(uv.x * 150.0, asin(dir.y) * 55.2);                     // 150 cells once around the sky, and the noise joins there
  let warp = (vec2f(ring(q, 150.0), ring(q + 40.0, 150.0)) - 0.5) * vec2f(0.0030, 0.0110) + (vec2f(ring(q * 3.1 + 7.0, 465.0), ring(q * 3.1 + 71.0, 465.0)) - 0.5) * vec2f(0.0013, 0.0050);
  let at = uv + warp; let k = textureSampleLevel(cloudTex, sLinear, vec2f(fract(at.x), at.y), 0.0); if (k.b < 0.01) { return vec3f(0.0); }
  let s = frame.sun.xyz; let to = normalize(vec2f(sin(atan2(s.x, -s.z) - atan2(dir.x, -dir.z)), (asin(s.y) - asin(dir.y)) * 2.0) + 1e-3) * 0.16; let p = q * 1.9;
  let n = ring(p, 285.0) * 0.50 + ring(p * 2.4 + 11.0, 684.0) * 0.30 + ring(p * 5.2 + 23.0, 1482.0) * 0.20; let o = ring(p + to * 1.6, 285.0) * 0.50 + ring((p + to) * 2.4 + 11.0, 684.0) * 0.30;
  let cut = n * 0.58; let a = smoothstep(0.0, 1.0, (k.b - cut) / (1.0 - cut) * 1.15); let relief = 1.0 + clamp((n - ring(p * 5.2 + 23.0, 1482.0) * 0.20 - o) * 1.7, -0.32, 0.42);
  return vec3f(k.r * relief, k.g * (0.75 + 0.25 * relief), 0.0) / max(k.b, 0.35) + vec3f(0.0, 0.0, a);
}
fn skyBehind(dir: vec3f) -> vec3f { let k = cloudAt(dir); return clouds(dir, skyRadiance(dir) + (sunDisc(dir) + stars(dir)) * (1.0 - 0.9 * k.b), k); }
`;

/** Sky, clouds and a plain ground half as a latitude-longitude panorama for reflections. */
export const PANORAMA = /* wgsl */`${FRAME}${MATHS}
@group(1) @binding(0) var skyLut: texture_2d<f32>;
@group(1) @binding(1) var cloudTex: texture_2d<f32>;
${SKY}
@fragment fn fs(i: FS) -> @location(0) vec4f {
  let a = (i.uv.x - 0.5) * 2.0 * PI; let e = i.uv.y * PI; let dir = vec3f(sin(e) * sin(a), cos(e), -sin(e) * cos(a)); let up = vec3f(dir.x, max(dir.y, 0.004), dir.z);
  let s = skyRadiance(normalize(up)) + frame.night.x * vec3f(0.55, 0.68, 0.95) * pow(sat(dot(dir, frame.sun.xyz)), 400.0) * 1.2; let k = textureSampleLevel(cloudTex, sLinear, cloudUv(normalize(up)), 0.0); let cs = dot(dir, frame.sun.xyz); let halo = 0.55 + 2.4 * pow(sat(cs), 9.0) + 0.35 * sat(-cs);
  let sky = mix(s, frame.sunE.rgb * k.r * halo * 0.30 + frame.sh[0].rgb * k.g * 1.9, k.b);
  let g = frame.ground.rgb * 1.1; return vec4f(mix(g, sky, smoothstep(-0.03, 0.02, dir.y)), 1.0);
}`;
