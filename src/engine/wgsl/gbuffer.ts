/** What every opaque surface writes. Targets: albedo + occlusion, normal + roughness, material, screen velocity. */

export const G_FORMATS: GPUTextureFormat[] = ['rgba8unorm-srgb', 'rgb10a2unorm', 'rgba8unorm', 'rg16float'];
export const DEPTH: GPUTextureFormat = 'depth32float';
/** Shading models, stored in material.b */
export const MODEL = { standard: 0, foliage: 1, cloth: 2, skin: 3, paint: 4, field: 5, grass: 6, glass: 7 } as const;

export const GBUFFER = /* wgsl */`
const M_STANDARD = 0.0; const M_FOLIAGE = 1.0; const M_CLOTH = 2.0; const M_SKIN = 3.0; const M_PAINT = 4.0; const M_FIELD = 5.0; const M_GRASS = 6.0;
struct GOut { @location(0) albedo: vec4f, @location(1) nr: vec4f, @location(2) mat: vec4f, @location(3) vel: vec2f }
fn velocity(frag: vec4f, prev: vec4f) -> vec2f { return frag.xy * frame.res.zw - frame.jitter.xy - (prev.xy / prev.w * vec2f(0.5, -0.5) + 0.5); }
// mat: metallic, translucency (or sheen), shading model, light given off in units of paper in the sun
fn gOut(albedo: vec3f, ao: f32, n: vec3f, rough: f32, mat: vec4f, frag: vec4f, prev: vec4f) -> GOut {
  let d = (textureLoad(blueNoise, vec2i(frag.xy) & vec2i(127), 0).rg - 0.5) / 1023.0;
  return GOut(vec4f(albedo, ao), vec4f(octEncode(n) * 0.5 + 0.5 + d, rough, 0.0), vec4f(mat.x, mat.y, (mat.z + 0.5) / 8.0, sat(mat.w / 16.0)), velocity(frag, prev));
}
// leaves and grass: 0 = nothing here; the history of the picture averages the dither into soft edges
fn cutAlpha(a: f32, mip: f32, frag: vec2f, keen: f32) -> f32 { return select(1.0, 0.0, a * (1.0 + mip * keen) < mix(0.5, 0.18 + 0.5 * ign(frag, frame.lens.z), sat(mip * 0.4))); }
fn covered(o: GOut, a: f32) -> GOut { return o; }
fn tangentNormal(xy: vec2f) -> vec3f { return vec3f(xy, sqrt(max(0.0, 1.0 - dot(xy, xy)))); }
`;

/** Ground cover from the control maps; used by the terrain and by the edge of the road. Group 2. */
export const GROUND = /* wgsl */`
@group(2) @binding(0) var heightTex: texture_2d<f32>;
@group(2) @binding(1) var farTex: texture_2d<f32>;
@group(2) @binding(2) var normalTex: texture_2d<f32>;
@group(2) @binding(3) var farNormalTex: texture_2d<f32>;
@group(2) @binding(4) var controlTex: texture_2d<f32>;
@group(2) @binding(5) var lightTex: texture_2d<f32>;
@group(2) @binding(6) var roadTex: texture_2d<f32>;
@group(2) @binding(7) var tilesA: texture_2d_array<f32>;
@group(2) @binding(8) var tilesN: texture_2d_array<f32>;
const NEAR = 4096.0; const NEAR_N = 2048.0; const FAR = 32768.0; const FAR_N = 1024.0;
const TILE = array<f32, 7>(3.0, 4.0, 3.0, 6.0, 3.0, 2.0, 3.0);   // drygrass scrub dirt rock sand gravel concrete

struct Cover { albedo: vec3f, n: vec3f, rough: f32, ao: f32, trans: f32 }
struct Tile { a: vec4f, n: vec3f }

fn tile(layer: i32, uv: vec2f, gx: vec2f, gy: vec2f) -> Tile {
  let k = 1.0 / TILE[layer] * exp2(frame.wind.w); let q = uv / TILE[layer];
  return Tile(textureSampleGrad(tilesA, sAniso, q, layer, gx * k, gy * k), textureSampleGrad(tilesN, sAniso, q, layer, gx * k, gy * k).xyz);
}
// two copies at different scale and angle, mixed by noise, so that no repeat shows
fn tileFree(layer: i32, uv: vec2f, gx: vec2f, gy: vec2f, mixer: f32) -> Tile {
  let a = tile(layer, uv, gx, gy); let c = 0.7986; let s = 0.6018; let r = mat2x2f(c, s, -s, c) * 0.83;
  let b = tile(layer, r * uv + vec2f(3.1, 7.7), r * gx, r * gy);
  let m = smoothstep(0.35, 0.65, mixer + (b.a.a - a.a.a) * 0.5);
  let bn = transpose(mat2x2f(c, s, -s, c)) * (b.n.xy * 2.0 - 1.0) * 0.5 + 0.5;
  return Tile(mix(a.a, b.a, m), mix(a.n, vec3f(bn, b.n.z), m));
}

// tufts with gaps between them, sharp enough to read as plants and not as dunes
fn tufts(p: vec2f) -> f32 { return smoothstep(0.37, 0.60, vnoise(p) * 0.62 + vnoise(p * vec2f(2.13, 1.93) + 17.0) * 0.38); }
fn cover(wp: vec3f, base: vec3f, dist: f32, edge: f32, gx: vec3f, gy: vec3f) -> Cover {
  let uvN = wp.xz / NEAR + 0.5; let inside = max(abs(wp.x), abs(wp.z)) < NEAR * 0.5 - 2.0;
  let big = fbm2(wp.xz / 90.0); let mid = fbm2(wp.xz / 13.0 + 40.0); let fine = vnoise(wp.xz * 0.9);
  var c = textureSampleLevel(controlTex, sLinear, uvN, 0.0); var l = textureSampleLevel(lightTex, sLinear, uvN, 0.0);
  let slope = 1.0 - base.y;
  if (!inside) { // the far hills: straw on the open slopes, scrub on the shady ones, rock where it is steep
    let shade = sat(0.5 - 0.9 * dot(base.xz, normalize(vec2f(0.6, 0.8))) + (big - 0.5) * 1.6);
    c = vec4f(sat(1.0 - shade), shade * 0.9, 0.12, smoothstep(0.34, 0.55, slope)); l = vec4f(1.0, 0.0, smoothstep(9.0, 3.0, wp.y) * step(slope, 0.2), 0.2);
  }
  var w = array<f32, 5>(c.r * 0.95 + 0.06, c.g * 0.95, c.b, max(c.a, smoothstep(0.30, 0.46, slope + (mid - 0.5) * 0.12)), l.b * 1.3);
  w[2] += smoothstep(3.6, 1.2, edge + (mid - 0.5) * 2.4) * 0.65 * step(-0.5, edge);
  if (w[3] > 0.5) { w[0] *= 0.6; w[1] *= 0.6; }
  var top = 0.0; var sumA = vec4f(0.0); var sumN = vec3f(0.0); var sumR = 0.0; var sumW = 0.0;
  let near = 1.0 - smoothstep(180.0, 420.0, dist);
  let gxz = gx.xz; let gyz = gy.xz;
  var t: array<Tile, 5>; var h: array<f32, 5>;
  for (var k = 0; k < 5; k++) {
    h[k] = 0.0; if (w[k] < 0.03) { continue; }
    if (k == 3) { // rock hangs on walls: project from the side
      let b = pow(abs(base), vec3f(4.0)); let s = 1.0 / (b.x + b.y + b.z);
      let tx = tile(3, wp.zy, gx.zy, gy.zy); let tz = tile(3, wp.xy, gx.xy, gy.xy); let kx = (b.x + b.y * 0.5) * s; let kz = 1.0 - kx;
      t[k] = Tile(tx.a * kx + tz.a * kz, tx.n * kx + tz.n * kz);
    } else { t[k] = tileFree(k, wp.xz, gxz, gyz, fine); }
    h[k] = w[k] + (t[k].a.a - 0.5) * 0.55 * near; top = max(top, h[k]);
  }
  var grass = 0.0;
  for (var k = 0; k < 5; k++) {
    if (w[k] < 0.03) { continue; }
    let q = max(h[k] - top + 0.18, 0.0); sumW += q; sumA += t[k].a * q; sumN += t[k].n * q; if (k == 0) { grass = q; }
  }
  sumW = max(sumW, 1e-4); sumA /= sumW; sumN /= sumW; grass /= sumW;
  var o: Cover; var col = sumA.rgb;
  // seen from afar the blades, not the thatch, make the colour; they vary from bleached to rust over the hills
  col = mix(col * vec3f(0.93, 1.10, 1.15), col, sat(w[3] + l.b));
  let straw = mix(vec3f(0.300, 0.250, 0.126), vec3f(0.430, 0.372, 0.208), big) * mix(0.80, 1.14, mid);
  let far = smoothstep(25.0, 130.0, dist);
  col = mix(col, straw, grass * far * 0.85);
  col = mix(col, vec3f(0.105, 0.11, 0.055), w[1] / (w[0] + w[1] + 0.3) * far * 0.45);
  col *= mix(0.80, 1.18, big) * mix(0.9, 1.1, mid); col = mix(vec3f(luma(col)), col, 0.86);
  // standing grass has clumps, gaps and shade between the stems. Their size follows the distance, so that they are always a few pixels wide
  let stand = max(grass, 0.6 * sat(w[1])) * smoothstep(5.0, 20.0, dist) * (1.0 - sat(w[3]));
  if (stand > 0.02) {
    let px = dist * frame.lens.y * 2.0 * frame.res.w / sqrt(max(0.1, abs(dot(base, normalize(frame.cam.xyz - wp)))));
    let o = clamp(log2(px * 4.5 / 0.24), 0.0, 3.6); let c0 = 0.24 * exp2(floor(o)); let v = mix(tufts(wp.xz / c0), tufts(wp.xz / (c0 * 2.0)), fract(o)); let seen = stand * (1.0 - smoothstep(0.55, 1.5, px));
    col *= mix(vec3f(1.0), mix(vec3f(0.55, 0.52, 0.50), vec3f(1.20, 1.18, 1.13), v), seen);
    // low grey-green bushes and forbs in drifts, and the narrow trails that cattle tread along the contours
    let forb = smoothstep(0.53, 0.62, fbm2(wp.xz / 6.5 + 23.0) + (v - 0.5) * 0.10) * (1.0 - smoothstep(0.9, 2.6, px)); col = mix(col, vec3f(0.150, 0.146, 0.082), forb * stand * 0.42);
    let y = wp.y / 1.7 + (mid - 0.5) * 1.5 + (vnoise(wp.xz * 0.21) - 0.5) * 0.8; let line = 1.0 - smoothstep(0.05, 0.17, abs(fract(y) - 0.5)); col *= 1.0 - 0.30 * line * stand * smoothstep(0.045, 0.12, slope) * smoothstep(0.35, 0.6, vnoise(wp.xz / 19.0 + 3.0)) * (1.0 - smoothstep(0.16, 0.5, px));
  }
  col = mix(col, col * vec3f(0.72, 0.95, 0.55), l.a * 0.6 * (1.0 - w[3]));
  let xy = (sumN.xy * 2.0 - 1.0) * mix(0.25, 1.0, near);
  // tangent frame of a height field: x east, y north
  let nn = normalize(base + vec3f(xy.x, 0.0, -xy.y) * (1.0 - 0.4 * grass));
  o.n = nn; o.rough = clamp(sumN.z, 0.35, 1.0); o.ao = mix(1.0, 0.55 + 0.45 * smoothstep(0.1, 0.6, sumA.a), near * 0.8); o.trans = grass * mix(0.35, 0.8, far) * c.r;
  // wet sand and sea floor
  let wet = smoothstep(1.7, 0.35, wp.y + (mid - 0.5) * 0.7) * step(0.02, l.b + step(wp.y, 0.5));
  col *= mix(1.0, 0.42, wet); o.rough = mix(o.rough, 0.22, wet * 0.8); o.trans *= 1.0 - wet;
  o.albedo = col; return o;
}
`;

/** Real depth in the ground close to the eye (Ultra): the look follows the heights in the alpha of the tiles down to where it meets them, and from there the sun is
 *  searched for among the bumps. The mesh is the top of the stones; everything lies a little below it. RELIEF = steps, 0 = not there at all. Goes after GROUND. */
export const DEPTHS = /* wgsl */`
override RELIEF = 0;
const DEEP = array<f32, 6>(0.060, 0.070, 0.036, 0.130, 0.016, 0.042);      // metres from the highest to the lowest point, as TILE
struct Skin { layer: i32, p: vec3f, uv: vec2f, ex: vec3f, ey: vec3f, m: f32, lod: f32 }        // ex, ey: how the place in the tile changes along the ground
struct Dip { by: vec3f, down: f32, shadow: f32 }                             // along the surface to the place seen, metres below it, share of the sun kept away
fn low(layer: i32, uv: vec2f, lod: f32) -> f32 { return sat(0.5 - (textureSampleLevel(tilesA, sAniso, uv / TILE[layer], layer, lod).a - 0.5) * 1.7); }     // 0 top, 1 bottom
fn lowAt(k: Skin, by: vec3f, more: f32) -> f32 {
  let l = k.lod + more; if (k.layer == 3) { let q = k.p + by; return mix(low(3, q.xy, l), low(3, q.zy, l), k.m); }
  let uv = k.uv + vec2f(dot(by, k.ex), dot(by, k.ey)); var a = 0.0; if (k.m < 0.97) { a = low(k.layer, uv, l); } if (k.m <= 0.03) { return a; }
  return mix(a, low(k.layer, mat2x2f(0.7986, 0.6018, -0.6018, 0.7986) * 0.83 * uv + vec2f(3.1, 7.7), l), k.m);          // the second copy of tileFree
}
fn dip(k: Skin, deep: f32, n: vec3f, wp: vec3f) -> Dip {
  let v = normalize(frame.cam.xyz - wp); let nv = max(dot(n, v), 0.10); let go = -(v - n * dot(n, v)) / nv * deep; let count = max(3, min(i32(f32(RELIEF) * (1.25 - 0.75 * nv)), RELIEF)); let part = 1.0 / f32(count);
  var t = 0.0; var here = lowAt(k, vec3f(0.0), 0.0); var last = here; for (var i = 0; i < count; i++) { if (t >= here) { break; } last = here - t; t += part; here = lowAt(k, go * t, 0.0); }
  if (t > 0.0) { let over_ = max(t - here, 0.0); t -= part * over_ / max(over_ + last, 1e-4); }
  let S = frame.sun.xyz; let ns = dot(n, S); var dark = 0.0;
  if (ns > 0.01) { let to = (S - n * ns) / max(ns, 0.16) * deep; for (var i = 1; i <= 4; i++) { let f = pow(f32(i) * 0.24, 1.4); let h = t * (1.0 - f); dark = max(dark, (h - lowAt(k, go * t + to * t * f, 0.5) - 0.02) * (1.15 - 0.6 * f)); } }
  return Dip(go * t, deep * t, 0.85 * smoothstep(0.0, 0.34, dark));
}
// the ground of cover(): the kind that lies on top decides the depth, and none where two kinds meet as equals
fn dipLand(wp: vec3f, base: vec3f, dist: f32, edge: f32, gx: vec3f, gy: vec3f, share: f32) -> Dip {
  let none = Dip(vec3f(0.0), 0.0, 0.0); let uvN = wp.xz / NEAR + 0.5; if (max(abs(wp.x), abs(wp.z)) > NEAR * 0.5 - 2.0) { return none; }
  let c = textureSampleLevel(controlTex, sLinear, uvN, 0.0); let l = textureSampleLevel(lightTex, sLinear, uvN, 0.0); let mid = fbm2(wp.xz / 13.0 + 40.0);
  var w = array<f32, 5>(c.r * 0.95 + 0.06, c.g * 0.95, c.b, max(c.a, smoothstep(0.30, 0.46, 1.0 - base.y + (mid - 0.5) * 0.12)), l.b * 1.3); w[2] += smoothstep(3.6, 1.2, edge + (mid - 0.5) * 2.4) * 0.65 * step(-0.5, edge); if (w[3] > 0.5) { w[0] *= 0.6; w[1] *= 0.6; }
  var k = 0; var top = 0.0; var second = 0.0; for (var i = 0; i < 5; i++) { if (w[i] > top) { second = top; top = w[i]; k = i; } else { second = max(second, w[i]); } }
  let deep = DEEP[k] * share * smoothstep(0.0, 0.22, top - second) * (1.0 - smoothstep(8.0, 14.0, dist)); if (deep < 0.001) { return none; }
  var m = smoothstep(0.35, 0.65, vnoise(wp.xz * 0.9)); if (k == 3) { let b = pow(abs(base), vec3f(4.0)); m = (b.x + b.y * 0.5) / (b.x + b.y + b.z); }
  return dip(Skin(k, wp, wp.xz, vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), m, lodOf(k, gx, gy)), deep, base, wp);
}
fn lodOf(layer: i32, gx: vec3f, gy: vec3f) -> f32 { return max(0.0, 0.25 * log2(max(dot(gx, gx) * dot(gy, gy), 1e-14)) + log2(f32(textureDimensions(tilesA).x) / TILE[layer])); }
// what lies below the mesh moves a little differently across the picture than the mesh does
fn beneath(wp: vec3f, n: vec3f, down: f32) -> vec4f { let v = normalize(frame.cam.xyz - wp); return frame.prevViewProj * vec4f(wp - v * down / max(dot(n, v), 0.10), 1.0); }
`;

/** What glass, water, wires and particles write over the finished surfaces: premultiplied colour, and their motion where something records it. */
export const BLENDED = /* wgsl */`
struct Out { @location(0) c: vec4f, @location(1) v: vec4f }
fn over(c: vec4f) -> vec4f { return c; }
fn put(c: vec4f, frag: vec4f, prev: vec4f) -> Out { return Out(c, vec4f(frag.xy * frame.res.zw - frame.jitter.xy - (prev.xy / prev.w * vec2f(0.5, -0.5) + 0.5), 0.0, 1.0)); }
`;
