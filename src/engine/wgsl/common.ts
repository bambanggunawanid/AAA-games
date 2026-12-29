/** WGSL shared by all passes: the frame uniform (group 0) and small maths. `FRAME_FLOATS` and `F` must match the struct. */

export const MAX_LAMPS = 24;
/** Lamps at the head of the list that can throw shadows (see spots.ts); as many as there are parts in the last layer of the shadow map. */
export const MAX_SPOTS = 4;
export const FRAME_FLOATS = 256 + MAX_LAMPS * 12 + MAX_SPOTS * 20 + 32;
/** Float offsets into the frame uniform. */
export const F = {
  viewProj: 0, invViewProj: 16, cleanViewProj: 32, prevViewProj: 48, view: 64, shadow: 80, cam: 144, prevCam: 148, sun: 152, sunE: 156,
  res: 160, out: 164, jitter: 168, splits: 172, texel: 176, wind: 180, lens: 184, haze: 188, misc: 192, sh: 196, ground: 232, fogBeta: 236, hero: 240, night: 244, lamps: 256, spotView: 256 + MAX_LAMPS * 12, spot: 256 + MAX_LAMPS * 12 + MAX_SPOTS * 16,
  shade: 256 + MAX_LAMPS * 12 + MAX_SPOTS * 20,
} as const;

export const FRAME = /* wgsl */`
struct Frame {
  viewProj: mat4x4f, invViewProj: mat4x4f, cleanViewProj: mat4x4f, prevViewProj: mat4x4f, view: mat4x4f,
  shadow: array<mat4x4f, 4>,
  cam: vec4f,        // eye, near plane
  prevCam: vec4f,    // previous eye, dt
  sun: vec4f,        // direction to the sun, time
  sunE: vec4f,       // sunlight on a surface facing the sun, previous time
  res: vec4f,        // render size, 1 / size
  outRes: vec4f,     // output size, 1 / size
  jitter: vec4f,     // sub-pixel offset in uv, previous one
  splits: vec4f,     // far distance of each shadow cascade
  texel: vec4f,      // metres per shadow texel
  wind: vec4f,       // direction x z, strength, how many levels finer textures are read, because later pictures add up (0 or less)
  lens: vec4f,       // tan(fov/2) x y, frame number, exposure
  haze: vec4f,       // dust density, height falloff, dust reach, mie g
  misc: vec4f,       // metres across a shadow box, ao strength, speed 0..1, debug view
  sh: array<vec4f, 9>,   // sky irradiance / pi
  ground: vec4f,     // light bounced off sunlit ground
  fogBeta: vec4f,    // extinction of clear air per metre
  hero: vec4f,       // rider position, least share of the newest frame while the history is short
  night: vec4f,      // 0 day .. 1 night, how many lamps burn, brightness of paper in the sun, steps of the search for reflections in water and glass
  spare: array<vec4f, 2>,
  lamps: array<vec4f, ${MAX_LAMPS * 3}>,   // place + reach (below zero: it moves), colour + cosine of the outer cone, direction + cosine of the inner cone
  spotView: array<mat4x4f, ${MAX_SPOTS}>,   // what the first lamps see, for their shadows
  spot: array<vec4f, ${MAX_SPOTS}>,   // strength of the shadow (0: none), tangent of half the angle of view, radius of the lamp, near plane
  shade: array<vec4f, 8>,   // the light way, see shade.ts: three layers of baked shadow, first and last metre that can be read; then what moves
}
@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var sAniso: sampler;      // repeat, trilinear, anisotropic
@group(0) @binding(2) var sLinear: sampler;     // clamp, trilinear
@group(0) @binding(3) var blueNoise: texture_2d<f32>;
`;

export const MATHS = /* wgsl */`
const PI = 3.14159265;
fn sat(x: f32) -> f32 { return clamp(x, 0.0, 1.0); }
fn sat3(x: vec3f) -> vec3f { return clamp(x, vec3f(0.0), vec3f(1.0)); }
fn sq(x: f32) -> f32 { return x * x; }
fn luma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }
fn hash11(p: f32) -> f32 { var x = fract(p * 0.1031); x *= x + 33.33; x *= x + x; return fract(x); }
fn hash21(p: vec2f) -> f32 { var q = fract(vec3f(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
fn hash22(p: vec2f) -> vec2f { var q = fract(vec3f(p.xyx) * vec3f(0.1031, 0.1030, 0.0973)); q += dot(q, q.yzx + 33.33); return fract((q.xx + q.yz) * q.zy); }
fn hashU(x: u32) -> u32 { var h = x * 0x9E3779B1u; h ^= h >> 15u; h *= 0x85EBCA77u; h ^= h >> 13u; h *= 0xC2B2AE3Du; return h ^ (h >> 16u); }
fn unitU(h: u32) -> f32 { return f32(h & 0xffffffu) / 16777216.0; }
fn vnoise(p: vec2f) -> f32 {
  let i = floor(p); let f = p - i; let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash21(i), hash21(i + vec2f(1.0, 0.0)), u.x), mix(hash21(i + vec2f(0.0, 1.0)), hash21(i + vec2f(1.0, 1.0)), u.x), u.y);
}
fn fbm2(p: vec2f) -> f32 { return vnoise(p) * 0.53 + vnoise(p * 2.07 + 17.1) * 0.28 + vnoise(p * 4.31 + 5.7) * 0.19; }
fn octEncode(n: vec3f) -> vec2f {
  let m = n.xy / (abs(n.x) + abs(n.y) + abs(n.z)); let s = select(vec2f(-1.0), vec2f(1.0), m >= vec2f(0.0));
  return select((1.0 - abs(m.yx)) * s, m, n.z >= 0.0);
}
fn octDecode(e: vec2f) -> vec3f {
  var n = vec3f(e, 1.0 - abs(e.x) - abs(e.y)); let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0); n.y += select(t, -t, n.y >= 0.0); return normalize(n);
}
fn qrot(q: vec4f, v: vec3f) -> vec3f { let t = 2.0 * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }
fn srgbToLinear(c: vec3f) -> vec3f { return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045)); }
fn unpackTint(t: u32) -> vec3f { return srgbToLinear(vec3f(f32((t >> 16u) & 255u), f32((t >> 8u) & 255u), f32(t & 255u)) / 255.0); }
fn rot2(v: vec2f, a: f32) -> vec2f { let c = cos(a); let s = sin(a); return vec2f(v.x * c - v.y * s, v.x * s + v.y * c); }
// Interleaved gradient noise that moves every frame, for the temporal filter to average.
fn ign(p: vec2f, frameNo: f32) -> f32 { return fract(52.9829189 * fract(dot(p + 5.588238 * (frameNo % 64.0), vec2f(0.06711056, 0.00583715)))); }
`;

export const POSITION = /* wgsl */`
fn worldAt(uv: vec2f, depth: f32) -> vec3f { let p = frame.invViewProj * vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), max(depth, 1e-7), 1.0); return p.xyz / p.w; }
fn viewDist(depth: f32) -> f32 { return frame.cam.w / max(depth, 1e-7); }
fn viewRay(uv: vec2f) -> vec3f { let p = frame.invViewProj * vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.5, 1.0); return normalize(p.xyz / p.w - frame.cam.xyz); }
fn blue(p: vec2u) -> vec2f { let o = vec2u(u32(frame.lens.z) * 47u, u32(frame.lens.z) * 29u); return textureLoad(blueNoise, vec2i((p + o) & vec2u(127u)), 0).rg; }
`;

/** Clear sky, clouds and distance haze. Needs `skyLut` and `cloudTex` bound by the pass. */
export const SKY = /* wgsl */`
fn skyUv(dir: vec3f) -> vec2f {
  let h = normalize(frame.sun.xz); let d = dir.xz / max(length(dir.xz), 1e-5); let az = acos(clamp(dot(d, h), -1.0, 1.0)) / PI;
  let el = asin(clamp(dir.y, -1.0, 1.0)) / (PI * 0.5); let v = 0.5 + 0.5 * sign(el) * sqrt(abs(el));
  return vec2f(sqrt(az), v);
}
fn skyRadiance(dir: vec3f) -> vec3f { return textureSampleLevel(skyLut, sLinear, skyUv(dir), 0.0).rgb; }
fn cloudUv(dir: vec3f) -> vec2f { return vec2f(atan2(dir.x, -dir.z) / (2.0 * PI) + 0.5, 1.0 - sqrt(sat((asin(clamp(dir.y, -1.0, 1.0)) + 0.02) / 1.2))); }
fn airLight(dir: vec3f) -> vec3f { return skyRadiance(normalize(vec3f(dir.x, max(dir.y, 0.0) * 0.6 + 0.018, dir.z))); }
fn airExtinction(y0: f32, y1: f32, dist: f32) -> vec3f { let m = 0.5 * (y0 + y1); return exp(-frame.fogBeta.xyz * dist * exp(-max(m, 0.0) / 1400.0)); }
fn hg(c: f32, g: f32) -> f32 { let k = 1.0 + g * g - 2.0 * g * c; return (1.0 - g * g) / (4.0 * PI * k * sqrt(k)); }
// Air and dust between the eye and a point, for everything drawn after the lighting pass.
fn applyAir(c: vec3f, p: vec3f) -> vec3f {
  let v = p - frame.cam.xyz; let d = length(v); let dir = v / max(d, 1e-4); let t = airExtinction(frame.cam.y, p.y, d);
  return c * t + airLight(dir) * (1.0 - t);
}
fn shIrradiance(n: vec3f) -> vec3f {
  return max(vec3f(0.0), frame.sh[0].rgb + frame.sh[1].rgb * n.y + frame.sh[2].rgb * n.z + frame.sh[3].rgb * n.x + frame.sh[4].rgb * (n.x * n.y) + frame.sh[5].rgb * (n.y * n.z)
    + frame.sh[6].rgb * (3.0 * n.z * n.z - 1.0) + frame.sh[7].rgb * (n.x * n.z) + frame.sh[8].rgb * (n.x * n.x - n.y * n.y));
}
`;
