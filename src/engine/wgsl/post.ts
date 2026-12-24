/** Screen-space passes: ambient occlusion, dust in the light, temporal filter with upscaling, motion blur, bloom, final grade. */
import { FRAME, MATHS, POSITION, SKY } from './common.ts';
import { EVENING } from '../evening.ts';
import { HILL_SUN, SHADOW } from './light.ts';

/** Horizon-based ambient occlusion at half size. Out: occlusion, distance. */
export const AO = /* wgsl */`${FRAME}${MATHS}
@group(1) @binding(0) var gDepth: texture_depth_2d;
@group(1) @binding(1) var gNormal: texture_2d<f32>;
@group(1) @binding(2) var gVel: texture_2d<f32>;
@group(1) @binding(3) var last: texture_2d<f32>;
override SLICES = 2; override STEPS = 5; override BOUNCE = 0;
${POSITION}
fn vpos(px: vec2f) -> vec3f { let q = clamp(px, vec2f(0.0), frame.res.xy - 1.0); let z = viewDist(textureLoad(gDepth, vec2i(q), 0)); let ndc = (floor(q) + 0.5) * frame.res.zw * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0); return vec3f(ndc * frame.lens.xy, -1.0) * vec3f(z, z, z); }
// Light that bounces once: what the last picture shows along the horizon, weighted with the share of the view it fills. Where it stands far enough away not to be
// counted as occlusion it takes the place of the sky or ground that the lighting assumes there, so shade under trees and walls gets deeper and sunlit things glow onto their neighbours.
fn arc(h: f32, g: f32) -> f32 { return cos(g) + 2.0 * h * sin(g) - cos(2.0 * h - g); }
fn gather(px: vec2f, P: vec3f, V: vec3f, N: vec3f, z: f32, close: f32, noise: vec2f) -> vec3f {
  let reach = 6.0 + 0.30 * z; let pr = clamp(reach / z / frame.lens.y * frame.res.y * 0.5, 8.0, 0.36 * frame.res.y); var sum = vec3f(0.0);
  for (var s = 0; s < BOUNCE; s++) {
    let a = (f32(s) + noise.x) * PI / f32(max(BOUNCE, 1)); let dir = vec2f(cos(a), sin(a)); let dv = vec3f(dir.x, -dir.y, 0.0); let ortho = dv - V * dot(dv, V); let ax = normalize(cross(dv, V)); let pn = N - ax * dot(N, ax); let pl = max(length(pn), 1e-4);
    let g = sign(dot(ortho, pn)) * acos(clamp(dot(pn, V) / pl, -1.0, 1.0));
    for (var side = 0; side < 2; side++) { let sg = f32(side) * 2.0 - 1.0; var edge = PI * 0.5;          // angle from the normal to the horizon so far
      for (var k = 0; k < 7; k++) {
        let t = (f32(k) + noise.y * 0.9 + 0.1) / 7.0; let at = px + dir * sg * max(t * t * pr, f32(k) * 1.5 + 1.5); if (any(at < vec2f(0.0)) || any(at >= frame.res.xy)) { break; }
        let q = vpos(at) - P; let l = length(q); if (l > reach * 1.5) { continue; }
        let c = mix(dot(q, V) / max(l, 1e-4), -1.0, sat(l / reach * 1.6 - 1.0)); let e = sg * (sg * acos(clamp(c, -1.0, 1.0)) - g); if (e >= edge) { continue; }
        let from_ = edge; edge = max(e, -PI * 0.5); let w = pl * 0.25 * (arc(g + sg * from_, g) - arc(g + sg * edge, g)); if (w < 0.002) { continue; }
        // only the side of things that the picture shows is known: it must face this point
        let nq = octDecode(textureLoad(gNormal, vec2i(at), 0).xy * 2.0 - 1.0); let face = sat(dot((frame.view * vec4f(nq, 0.0)).xyz, -q) / max(l, 1e-4) * 5.0); let uv = (floor(at) + 0.5) * frame.res.zw;
        let was = uv - textureLoad(gVel, vec2i(at), 0).xy; if (face <= 0.0 || any(was < vec2f(0.0)) || any(was > vec2f(1.0))) { continue; }
        var L = textureSampleLevel(last, sLinear, was, 0.0).rgb; L *= min(1.0, 2.5 / max(max(L.r, max(L.g, L.b)), 1e-3));
        let y = dot(frame.view[1].xyz, q) / max(l, 1e-4); let usual = mix(frame.ground.rgb, frame.sh[0].rgb + frame.sh[1].rgb * y, smoothstep(-0.25, 0.25, y)) * sat(l / close * 1.25 - 0.25);
        sum += w * face * (L - usual * 0.58);
      }
    }
  }
  return sum / f32(max(BOUNCE, 1));
}
@fragment fn fs(i: FS) -> @location(0) vec4f {
  let o = vec2f(f32(u32(frame.lens.z) & 1u), f32((u32(frame.lens.z) >> 1u) & 1u)); let px = floor(i.pos.xy) * 2.0 + o; let depth = textureLoad(gDepth, vec2i(min(px, frame.res.xy - 1.0)), 0);
  if (depth == 0.0) { return select(vec4f(1.0, 60000.0, 0.0, 0.0), vec4f(0.0, 0.0, 0.0, 1.0), BOUNCE > 0); }
  let P = vpos(px); let z = -P.z; let V = normalize(-P); let nw = octDecode(textureLoad(gNormal, vec2i(min(px, frame.res.xy - 1.0)), 0).xy * 2.0 - 1.0); let N = normalize((frame.view * vec4f(nw, 0.0)).xyz);
  let radius = 0.75 + z * 0.02; let pr = clamp(radius / z / frame.lens.y * frame.res.y * 0.5, 3.0, 110.0); let noise = blue(vec2u(i.pos.xy)); var sum = 0.0;
  for (var s = 0; s < SLICES; s++) {
    let a = (f32(s) + noise.x) * PI / f32(SLICES); let dir = vec2f(cos(a), sin(a)); let dv = vec3f(dir.x, -dir.y, 0.0); let ortho = dv - V * dot(dv, V); let ax = normalize(cross(dv, V)); let pn = N - ax * dot(N, ax); let pl = max(length(pn), 1e-4);
    let g = sign(dot(ortho, pn)) * acos(clamp(dot(pn, V) / pl, -1.0, 1.0)); var hc = vec2f(-1.0);
    for (var side = 0; side < 2; side++) { let sg = f32(side) * 2.0 - 1.0; var m = -1.0;
      for (var k = 0; k < STEPS; k++) { let t = (f32(k) + noise.y * 0.9 + 0.1) / f32(STEPS); let q = vpos(px + dir * sg * max(t * t * pr, f32(k) + 1.0)) - P; let l = length(q); let c = dot(q, V) / max(l, 1e-4); m = max(m, mix(c, -1.0, sat(l / radius * 1.25 - 0.25))); }
      hc[side] = m; }
    var h0 = -acos(clamp(hc.x, -1.0, 1.0)); var h1 = acos(clamp(hc.y, -1.0, 1.0)); h0 = g + max(h0 - g, -PI * 0.5); h1 = g + min(h1 - g, PI * 0.5);
    sum += pl * 0.25 * ((cos(g) + 2.0 * h0 * sin(g) - cos(2.0 * h0 - g)) + (cos(g) + 2.0 * h1 * sin(g) - cos(2.0 * h1 - g)));
  }
  let v = sat(sum / f32(SLICES)); let open = mix(1.0, pow(v, 1.25), frame.misc.y);
  if (BOUNCE > 0) { var c = vec3f(0.0); if (frame.lens.z >= 1.0) { c = gather(px, P, V, N, z, radius, fract(noise + vec2f(0.5, 0.25))); } return vec4f(c, open); }
  return vec4f(open, z, 0.0, 0.0);
}`;

/** 4 x 4 depth-aware average that removes the rotation noise. */
export const AO_BLUR = /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
@fragment fn fs(i: FS) -> @location(0) vec4f {
  let p = vec2i(i.pos.xy); let m = vec2i(textureDimensions(src)) - 1; let c = textureLoad(src, p, 0).rg; var s = 0.0; var w = 0.0;
  for (var y = -2; y < 2; y++) { for (var x = -2; x < 2; x++) { let q = textureLoad(src, clamp(p + vec2i(x, y), vec2i(0), m), 0).rg; let k = max(0.0, 1.0 - abs(q.g - c.g) / (0.06 * c.g + 0.02)) + 1e-4; s += q.r * k; w += k; } }
  return vec4f(s / w, c.g, 0.0, 0.0);
}`;

/** The same for occlusion with bounced light (rgb: light, a: occlusion); the distance comes from the depth buffer. */
export const BOUNCE_BLUR = /* wgsl */`${FRAME}
@group(1) @binding(0) var src: texture_2d<f32>;
@group(1) @binding(1) var gDepth: texture_depth_2d;
fn far(p: vec2i) -> f32 { let f = u32(frame.lens.z); return frame.cam.w / max(textureLoad(gDepth, min(p * 2 + vec2i(i32(f & 1u), i32((f >> 1u) & 1u)), vec2i(frame.res.xy) - 1), 0), 1e-7); }
@fragment fn fs(i: FS) -> @location(0) vec4f {
  let p = vec2i(i.pos.xy); let m = vec2i(textureDimensions(src)) - 1; let c = far(p); var s = vec4f(0.0); var w = 0.0;
  for (var y = -2; y < 2; y++) { for (var x = -2; x < 2; x++) { let q = clamp(p + vec2i(x, y), vec2i(0), m); let k = max(0.0, 1.0 - abs(far(q) - c) / (0.06 * c + 0.02)) + 1e-4; s += textureLoad(src, q, 0) * k; w += k; } }
  return s / w;
}`;

/** Sunlight scattered by dust along the first stretch of the view ray. Out: light added, light that remains. */
export const VOLUME = /* wgsl */`${FRAME}${MATHS}
@group(1) @binding(0) var gDepth: texture_depth_2d;
@group(1) @binding(1) var shadowMap: texture_depth_2d_array;
@group(1) @binding(2) var sShadow: sampler_comparison;
@group(1) @binding(3) var skyLut: texture_2d<f32>;
@group(1) @binding(4) var sunvisTex: texture_2d<f32>;
@group(1) @binding(5) var heightTex: texture_2d<f32>;
override STEPS = 18;
${POSITION}${SKY.replace(/fn cloudUv[^\n]*\n/, '')}${SHADOW}
fn ground(x: vec2f) -> f32 { let n = 256.0; return textureLoad(heightTex, vec2i(clamp((x / 4096.0 + 0.5) * n, vec2f(0.0), vec2f(n - 1.0))), 3).r; }
${HILL_SUN(4, 'ground(q)', '4096.0', '1.0')}
@fragment fn fs(i: FS) -> @location(0) vec4f {
  let px = vec2i(i.uv * frame.res.xy); let depth = textureLoad(gDepth, px, 0); let dir = viewRay(i.uv); var far = frame.haze.z; if (depth > 0.0) { far = min(far, distance(worldAt(i.uv, depth), frame.cam.xyz)); }
  let noise = blue(vec2u(i.pos.xy)).x; let S = frame.sun.xyz; let cs = dot(dir, S); let phase = hg(cs, frame.haze.w) * 0.62 + hg(cs, 0.45) * 0.30 + 0.08 / (4.0 * PI);
  let amb = (frame.sh[0].rgb * 1.6 + frame.ground.rgb * 0.5) * 0.5; var light = vec3f(0.0); var through = 1.0; var t0 = 0.0;
  for (var k = 0; k < STEPS; k++) {
    let t1 = far * pow((f32(k) + 1.0) / f32(STEPS), 1.7); let dt = t1 - t0; let t = t0 + dt * noise; t0 = t1; let p = frame.cam.xyz + dir * t; let g = ground(p.xz); let h = max(p.y - g, 0.0);
    let lumps = 0.65 + 0.7 * vnoise(p.xz * 0.11 + frame.wind.xy * frame.sun.w * 0.35); let dens = frame.haze.x * exp(-h * frame.haze.y) * lumps * smoothstep(0.0, 4.0, t + 1.0);
    var vis = 1.0; let c = cascadeOf(t); if (c < 4) { vis = shadowTap(c, p); } if (vis > 0.0) { vis *= hillSun(p, h); }
    let e = exp(-dens * dt); light += through * (1.0 - e) * (frame.sunE.rgb * vis * phase + amb); through *= e;
  }
  return vec4f(light, through);
}`;

/** Temporal filter that rebuilds a picture of the output size from fewer, jittered samples. The fourth channel of the history remembers for every pixel how much is known about it
 *  and how far away it was. */
export const TEMPORAL = /* wgsl */`${FRAME}${MATHS}
@group(1) @binding(0) var cur: texture_2d<f32>;
@group(1) @binding(1) var hist: texture_2d<f32>;
@group(1) @binding(2) var vel: texture_2d<f32>;
@group(1) @binding(3) var gDepth: texture_depth_2d;
@group(1) @binding(4) var plain: texture_2d<f32>;            // the same picture before particles and lights were added
const REST = 15.0; const RIDE = 9.0;                         // samples a pixel remembers: standing still, moving fast
const KEEN = 1.7;                                            // how sharply new samples are gathered, in finished pixels
const ROOM = 0.85;                                           // room around the present colours for a past that is not believed, in deviations
const SURE = 0.35; const OFF = 0.9;                          // difference between past and present, in deviations, that is believed and that is not
fn enc(c: vec3f) -> vec3f { let t = c / (1.0 + max(c.r, max(c.g, c.b))); return vec3f(0.25 * t.r + 0.5 * t.g + 0.25 * t.b, 0.5 * t.r - 0.5 * t.b, -0.25 * t.r + 0.5 * t.g - 0.25 * t.b); }
fn dec(y: vec3f) -> vec3f { let t = max(vec3f(y.x + y.y - y.z, y.x + y.z, y.x - y.y - y.z), vec3f(0.0)); return t / max(1.0 - max(t.r, max(t.g, t.b)), 1e-3); }
// samples known in quarters and distance in steps of two percent, as the bits of a half float that is always an ordinary number
fn pack(known: f32, far: f32) -> f32 { let n = u32(clamp(known, 0.0, 15.75) * 4.0 + 0.5) * 480u + u32(clamp((log2(far) + 3.0) * 32.0, 0.0, 479.0)); return unpack2x16float(((n / 30720u) << 15u) | (n % 30720u + 1024u)).x; }
fn open(v: f32) -> vec2f { let b = pack2x16float(vec2f(v, 0.0)) & 0xffffu; if ((b & 0x7fffu) < 1024u) { return vec2f(0.0); } let n = (b >> 15u) * 30720u + (b & 0x7fffu) - 1024u; return vec2f(f32(n / 480u) * 0.25, exp2((f32(n % 480u) + 0.5) / 32.0 - 3.0)); }
// where the camera's own motion takes what stands still at this place and depth
fn flow(uv: vec2f, z: f32) -> vec2f { let a = frame.invViewProj * vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), max(z, 1e-7), 1.0); let b = frame.prevViewProj * vec4f(a.xyz / a.w, 1.0); return uv - frame.jitter.xy - (b.xy / b.w * vec2f(0.5, -0.5) + 0.5); }
fn seen(uv: vec2f) -> vec3f { return enc(textureSampleLevel(hist, sLinear, uv, 0.0).rgb); }
fn past(uv: vec2f) -> vec3f {   // Catmull-Rom in five taps
  let s = frame.outRes.xy; let p = uv * s; let c = floor(p - 0.5) + 0.5; let f = p - c; let w0 = f * (-0.5 + f * (1.0 - 0.5 * f)); let w1 = 1.0 + f * f * (-2.5 + 1.5 * f); let w2 = f * (0.5 + f * (2.0 - 1.5 * f)); let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2; let u0 = (c - 1.0) / s; let u3 = (c + 2.0) / s; let u12 = (c + w2 / w12) / s; var o = vec4f(0.0);
  o += vec4f(textureSampleLevel(hist, sLinear, vec2f(u12.x, u0.y), 0.0).rgb, 1.0) * w12.x * w0.y; o += vec4f(textureSampleLevel(hist, sLinear, vec2f(u0.x, u12.y), 0.0).rgb, 1.0) * w0.x * w12.y;
  o += vec4f(textureSampleLevel(hist, sLinear, u12, 0.0).rgb, 1.0) * w12.x * w12.y; o += vec4f(textureSampleLevel(hist, sLinear, vec2f(u3.x, u12.y), 0.0).rgb, 1.0) * w3.x * w12.y; o += vec4f(textureSampleLevel(hist, sLinear, vec2f(u12.x, u3.y), 0.0).rgb, 1.0) * w12.x * w3.y;
  return max(o.rgb / o.a, vec3f(0.0));
}
@fragment fn fs(i: FS) -> @location(0) vec4f {
  let m = vec2i(frame.res.xy) - 1; let p = i.uv * frame.res.xy; let jit = frame.jitter.xy * frame.res.xy; let c = clamp(vec2i(floor(p + jit)), vec2i(0), m); let up = frame.outRes.x * frame.res.z; let keen = KEEN * up * up;
  var best = -1.0; var bp = c; var sum = vec3f(0.0); var sw = 0.0; var wide = vec3f(0.0); var ww = 0.0; var m1 = vec3f(0.0); var m2 = vec3f(0.0); var lo = vec3f(9.0); var hi = vec3f(-9.0);
  for (var k = 0; k < 9; k++) {
    let q = clamp(c + vec2i(k % 3, k / 3) - 1, vec2i(0), m); let z = textureLoad(gDepth, q, 0); if (z > best) { best = z; bp = q; }
    let s = enc(min(textureLoad(cur, q, 0).rgb, vec3f(400.0))); let d = vec2f(q) + 0.5 - jit - p; let r = dot(d, d); let w = exp(-keen * r); sum += s * w; sw += w; let v = exp(-1.6 * r); wide += s * v; ww += v; m1 += s; m2 += s * s; lo = min(lo, s); hi = max(hi, s);
  }
  wide /= ww; let soon = mix(wide, sum / max(sw, 1e-4), sat(sw * 4.0)); let far = frame.cam.w / max(best, 1e-5);
  // the motion of the nearest neighbour keeps edges clean, but at speed it is not quite the motion of this pixel, and that would add up from picture to picture: so the camera's share
  // is worked out for this very place, and only what the thing itself does is taken over. The sky has no motion of its own
  let q = (vec2f(bp) + 0.5) * frame.res.zw; var v = flow(i.uv + frame.jitter.xy, best); if (best > 0.0) { v += textureLoad(vel, bp, 0).rg - flow(q, best); }
  let was = i.uv - v; let fresh = sat(sw);
  // nothing known yet, or it was outside the picture: the soft reading, no coarse steps
  if (frame.lens.z < 1.0 || any(was < vec2f(0.0)) || any(was > vec2f(1.0))) { return vec4f(dec(mix(wide, soon, 0.35)), pack(fresh, far)); }
  let speed = length(v * frame.outRes.xy); let st = open(textureLoad(hist, clamp(vec2i(was * frame.outRes.xy), vec2i(0), vec2i(frame.outRes.xy) - 1), 0).a); var known = st.x;
  // something nearer stood here a moment ago
  let there = far + dot(frame.prevCam.xyz - frame.cam.xyz, vec3f(frame.view[0].z, frame.view[1].z, frame.view[2].z)); let bared = smoothstep(1.10, 1.35, max(min(there, 4000.0), 0.05) / st.y);                    // history cannot hold more than 4 km
  // particles and lights carry the motion of what is behind them, so there the present counts more
  let here = enc(min(textureLoad(cur, c, 0).rgb, vec3f(400.0))); let bare = enc(min(textureLoad(plain, c, 0).rgb, vec3f(400.0))); let airy = sat(length(here - bare) * 6.0 / (0.12 + bare.x));
  // is the past still true? Its average over the footprint of the nine samples is compared with theirs: single samples miss wires and edges, their average hardly does
  let mean = m1 / 9.0; let dev = sqrt(max(m2 / 9.0 - mean * mean, vec3f(0.0))); let mid = (vec2f(c) + 0.5 - jit) * frame.res.zw - v; let o = frame.res.zw * 0.8;
  let then = (seen(mid - o) + seen(mid + o) + seen(mid + vec2f(o.x, -o.y)) + seen(mid + vec2f(-o.x, o.y))) * 0.25; let gap = abs(then - mean) / (dev + 0.006 + 0.02 * mean.x); let trust = (1.0 - smoothstep(SURE, OFF, max(gap.x, max(gap.y, gap.z) * 0.7))) * (1.0 - airy);
  let old = enc(past(was)); let a = max(min(lo, soon), mean - dev * ROOM); let b = min(max(hi, soon), mean + dev * ROOM); let ext = (b - a) * 0.5 + 1e-4; let off = old - (a + b) * 0.5; let k = max(abs(off.x) / ext.x, max(abs(off.y) / ext.y, abs(off.z) / ext.z)); var h = old;
  if (k > 1.0) { h = mix((a + b) * 0.5 + off / k, old, trust); known = mix(min(known, 4.0), known, max(trust, sat(2.0 - k))); }
  known = min(known * (1.0 - 0.8 * bared * (1.0 - trust)), mix(mix(REST, RIDE, sat(speed / 30.0)), 2.5, airy)); let now = mix(wide, soon, sat(known * 0.5 + fresh)); let total = known + fresh;
  return vec4f(dec(mix(h, now, clamp(fresh / max(total, 1e-3), 0.012, 1.0))), pack(total, far));
}`;

/** Largest velocity per tile, then the largest among neighbours. */
export const TILE_MAX = /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
@fragment fn fs(i: FS) -> @location(0) vec4f {
  let s = vec2i(textureDimensions(src)); let o = vec2i(i.pos.xy) * 16; var m = vec2f(0.0); var l = 0.0;
  for (var y = 0; y < 16; y += 2) { for (var x = 0; x < 16; x += 2) { let v = textureLoad(src, min(o + vec2i(x + ((y >> 1) & 1), y), s - 1), 0).rg; let k = dot(v, v); if (k > l) { l = k; m = v; } } }
  return vec4f(m, 0.0, 0.0);
}`;
export const TILE_NEAR = /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>;
@fragment fn fs(i: FS) -> @location(0) vec4f {
  let s = vec2i(textureDimensions(src)); let o = vec2i(i.pos.xy); var m = vec2f(0.0); var l = 0.0;
  for (var y = -1; y <= 1; y++) { for (var x = -1; x <= 1; x++) { let v = textureLoad(src, clamp(o + vec2i(x, y), vec2i(0), s - 1), 0).rg; let k = dot(v, v); if (k > l) { l = k; m = v; } } }
  return vec4f(m, 0.0, 0.0);
}`;
export const BLUR = /* wgsl */`${FRAME}${MATHS}
@group(1) @binding(0) var src: texture_2d<f32>;
@group(1) @binding(1) var vel: texture_2d<f32>;
@group(1) @binding(2) var gDepth: texture_depth_2d;
@group(1) @binding(3) var tiles: texture_2d<f32>;
@group(1) @binding(4) var<uniform> o: vec4f;                 // shutter as a share of the frame step, focus distance, aperture, samples
${POSITION}
fn coc(z: f32) -> f32 { return clamp(o.z * abs(z - o.y) / max(z, 0.1), 0.0, 1.0) * 0.012; }
fn most(v: vec2f, aspect: f32) -> vec2f { return v * o.x * min(1.0, 0.055 / max(length(v * o.x / vec2f(1.0, aspect)), 1e-5)); }
fn reach(dist: f32, l: f32) -> f32 { return 1.0 - smoothstep(0.40, 0.60, dist / (l + 1.0)); }
@fragment fn fs(i: FS) -> @location(0) vec4f {
  let c = textureSampleLevel(src, sLinear, i.uv, 0.0).rgb; let n = blue(vec2u(i.pos.xy)); let px = vec2i(i.uv * frame.res.xy); let z = viewDist(textureLoad(gDepth, px, 0)); let aspect = frame.outRes.y * frame.outRes.z;
  if (o.z > 0.0) { // lens blur for title and finish shots
    let r0 = coc(z); var reach = r0; var s = c; var w = 1.0; let rot = n.x * 6.2832;
    // blurred things in front spill over sharp ones; what is behind never does
    for (var k = 0; k < 8; k++) { let a = (f32(k) + n.y) * 0.7854; let q = i.uv + vec2f(cos(a) * aspect, sin(a)) * select(0.0105, 0.0045, (k & 1) == 0); let zq = viewDist(textureLoad(gDepth, vec2i(clamp(q, vec2f(0.0), vec2f(0.9999)) * frame.res.xy), 0)); if (zq < z * 0.97) { reach = max(reach, coc(zq)); } }
    if (reach * frame.outRes.y < 0.45) { return vec4f(c, 1.0); }
    // the samples fill just the circle that is needed, so that nearly sharp parts stay free of grain
    for (var k = 0; k < 32; k++) { let f = f32(k) + 0.5; let r = sqrt(f / 32.0) * reach; let a = f * 2.399963 + rot; let q = i.uv + vec2f(cos(a) * aspect, sin(a)) * r; let zq = viewDist(textureLoad(gDepth, vec2i(clamp(q, vec2f(0.0), vec2f(0.9999)) * frame.res.xy), 0)); let rq = select(coc(zq), min(coc(zq), r0), zq > z); let k2 = smoothstep(0.0, 0.0018, rq - r + 0.0009); s += textureSampleLevel(src, sLinear, q, 0.0).rgb * k2; w += k2; }
    return vec4f(s / w, 1.0);
  }
  // the strongest motion nearby and the motion of this place, both no longer than the blur may be
  let vm = most(textureLoad(tiles, clamp(vec2i(i.uv * frame.res.xy / 16.0 + (n - 0.5) * 0.9), vec2i(0), vec2i(textureDimensions(tiles)) - 1), 0).rg, aspect); if (length(vm * frame.outRes.xy) < 0.8) { return vec4f(c, 1.0); }
  // edges are smooth in the picture but not in the depth: on them the thing in front counts
  var at = px; var near_ = textureLoad(gDepth, px, 0); for (var k = 0; k < 4; k++) { let e = 1 - 2 * (k & 1); let p = clamp(px + select(vec2i(0, e), vec2i(e, 0), k < 2), vec2i(0), vec2i(frame.res.xy) - 1); let d = textureLoad(gDepth, p, 0); if (d > near_) { near_ = d; at = p; } }
  let z1 = viewDist(near_); let vc = most(textureLoad(vel, at, 0).rg, aspect); let lc = length(vc * frame.outRes.xy); let N = i32(o.w); var s = c * 1e-3; var w = 1e-3;
  for (var k = 0; k < N; k++) {
    let d = select(vm, vc, (k & 1) == 1 && lc > 0.5) * ((f32(k) + n.y) / f32(N) - 0.5); let q = i.uv + d; if (any(q < vec2f(0.0)) || any(q > vec2f(1.0))) { continue; }
    let qp = vec2i(q * frame.res.xy); let zq = viewDist(textureLoad(gDepth, qp, 0)); let dist = length(d * frame.outRes.xy); let front = sat(1.0 - (zq - z1) / (0.04 * z1 + 0.05)); let back = sat(1.0 - (z1 - zq) / (0.04 * z1 + 0.05));
    // while the shutter is open, does the thing over there sweep across this place, or does this one move away and show what is there? If neither, this place stays
    // what it is, and the share of the samples that hit decides: a blurred edge fades out evenly. What hides behind something that stands still is not known and not counted
    let away = reach(dist, lc); let hit = max(front * reach(dist, length(most(textureLoad(vel, qp, 0).rg, aspect) * frame.outRes.xy)), back * away); let rest = (1.0 - hit) * (1.0 - away);
    s += textureSampleLevel(src, sLinear, q, 0.0).rgb * hit + c * rest; w += hit + rest;
  }
  return vec4f(s / w, 1.0);
}`;

/** Bloom: 13-tap downsample (first step limits fireflies), tent upsample. */
export const DOWN = /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>; @group(0) @binding(1) var s: sampler;
override FIRST = false;
fn t(uv: vec2f) -> vec3f { return max(textureSampleLevel(src, s, uv, 0.0).rgb, vec3f(0.0)); }
fn k(c: vec3f) -> vec4f { let w = select(1.0, 1.0 / (1.0 + max(c.r, max(c.g, c.b)) * 0.25), FIRST); return vec4f(c * w, w); }
@fragment fn fs(i: FS) -> @location(0) vec4f {
  let d = 1.0 / vec2f(textureDimensions(src)); let u = i.uv; let a = t(u + d * vec2f(-2.0, -2.0)); let b = t(u + d * vec2f(0.0, -2.0)); let c = t(u + d * vec2f(2.0, -2.0)); let e = t(u + d * vec2f(-2.0, 0.0)); let f = t(u); let g = t(u + d * vec2f(2.0, 0.0));
  let h = t(u + d * vec2f(-2.0, 2.0)); let j = t(u + d * vec2f(0.0, 2.0)); let l = t(u + d * vec2f(2.0, 2.0)); let m = t(u + d * vec2f(-1.0, -1.0)); let n = t(u + d * vec2f(1.0, -1.0)); let o = t(u + d * vec2f(-1.0, 1.0)); let p = t(u + d);
  let r = k((m + n + o + p) * 0.25) * 0.5 + k((a + b + e + f) * 0.25) * 0.125 + k((b + c + f + g) * 0.25) * 0.125 + k((e + f + h + j) * 0.25) * 0.125 + k((f + g + j + l) * 0.25) * 0.125; return vec4f(r.rgb / r.w, 1.0);
}`;
export const UP = /* wgsl */`
@group(0) @binding(0) var src: texture_2d<f32>; @group(0) @binding(1) var s: sampler;
override GAIN = 1.0;
@fragment fn fs(i: FS) -> @location(0) vec4f {
  let d = 1.0 / vec2f(textureDimensions(src)); var c = textureSampleLevel(src, s, i.uv, 0.0).rgb * 4.0;
  for (var k = 0; k < 4; k++) { let q = array<vec2f, 4>(vec2f(1.0, 0.0), vec2f(-1.0, 0.0), vec2f(0.0, 1.0), vec2f(0.0, -1.0))[k]; c += textureSampleLevel(src, s, i.uv + q * d, 0.0).rgb * 2.0; }
  for (var k = 0; k < 4; k++) { let q = array<vec2f, 4>(vec2f(1.0, 1.0), vec2f(-1.0, 1.0), vec2f(1.0, -1.0), vec2f(-1.0, -1.0))[k]; c += textureSampleLevel(src, s, i.uv + q * d, 0.0).rgb; }
  return vec4f(c / 16.0 * GAIN, 1.0);
}`;

/** Lens, film and display. */
export const FINAL = /* wgsl */`${FRAME}${MATHS}
@group(1) @binding(0) var src: texture_2d<f32>;
@group(1) @binding(1) var bloomTex: texture_2d<f32>;
@group(1) @binding(2) var gDepth: texture_depth_2d;
@group(1) @binding(3) var<uniform> o: vec4f;                 // fade to black, grain, sharpen, vignette
struct V { @builtin(position) pos: vec4f, @location(0) uv: vec2f, @location(1) @interpolate(flat) sun: vec4f }
@vertex fn vsFinal(@builtin(vertex_index) i: u32) -> V {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)); let c = frame.cleanViewProj * vec4f(frame.sun.xyz, 0.0); var s = vec4f(0.0);
  if (c.w > 0.0) { let uv = c.xy / c.w * vec2f(0.5, -0.5) + 0.5; var v = 0.0; for (var k = 0; k < 24; k++) { let f = f32(k) + 0.5; let r = sqrt(f / 24.0) * 0.011; let q = uv + vec2f(cos(f * 2.4) * frame.res.y / frame.res.x, sin(f * 2.4)) * r; if (all(q >= vec2f(0.0)) && all(q < vec2f(1.0))) { v += select(0.0, 1.0 / 24.0, textureLoad(gDepth, vec2i(q * frame.res.xy), 0) == 0.0); } }
    s = vec4f(uv, v, 1.0); }
  return V(vec4f(p * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), p, s);
}
// toe, straight middle and shoulder of a print film, after Uchimura
fn film(x: vec3f) -> vec3f {
  let P = 1.0; let a = 1.02; let m = 0.21; let l = 0.36; let c = 1.30; let l0 = (P - m) * l / a; let S0 = m + l0; let S1 = m + a * l0; let C2 = a * P / (P - S1); let CP = -C2 / P;
  let w0 = 1.0 - smoothstep(vec3f(0.0), vec3f(m), x); let w2 = step(vec3f(m + l0), x); let w1 = 1.0 - w0 - w2; let T = m * pow(max(x, vec3f(0.0)) / m, vec3f(c)); let L = m + a * (x - m); let S = P - (P - S1) * exp(CP * (x - S0)); return T * w0 + L * w1 + S * w2;
}
fn flare(uv: vec2f, sun: vec4f) -> vec3f {
  if (sun.z <= 0.0) { return vec3f(0.0); }
  let asp = frame.outRes.x / frame.outRes.y; let d = (uv - sun.xy) * vec2f(asp, 1.0); let r = length(d); let a = atan2(d.y, d.x);
  let rays = pow(abs(cos(a * 7.0 + 0.35)), 90.0) * 0.8 + pow(abs(cos(a * 7.0 + 0.35 + 0.224)), 240.0) * 0.45; var c = vec3f(1.0, 0.82, 0.55) * (rays * exp(-r * 7.5) * 0.50 + 0.008 / (r * r * 60.0 + 0.05));
  let axis = (vec2f(0.5) - sun.xy); let ghosts = array<vec4f, 5>(vec4f(0.55, 0.035, 0.030, 0.0), vec4f(0.9, 0.06, 0.018, 0.3), vec4f(1.35, 0.02, 0.035, 0.6), vec4f(1.62, 0.11, 0.010, 0.8), vec4f(2.05, 0.045, 0.016, 0.5));
  for (var k = 0; k < 5; k++) { let g = ghosts[k]; let q = length((uv - (sun.xy + axis * g.x)) * vec2f(asp, 1.0)) / g.y; let e = smoothstep(1.0, 0.86, q) * (0.35 + 0.65 * q * q); c += mix(vec3f(1.0, 0.55, 0.25), vec3f(0.4, 0.75, 0.65), g.w) * e * g.z; }
  return c * sun.z * frame.sunE.rgb * select(${EVENING.flare.toFixed(3)}, 0.33, frame.night.x > 0.5);
}
@fragment fn fs(i: V) -> @location(0) vec4f {
  let uv = i.uv; let q = uv - 0.5; let px = frame.outRes.zw; let ca = q * dot(q, q) * 0.0035;
  var c = textureSampleLevel(src, sLinear, uv, 0.0).rgb; c.r = textureSampleLevel(src, sLinear, uv + ca, 0.0).r; c.b = textureSampleLevel(src, sLinear, uv - ca, 0.0).b;
  // sharper where there is room between the darkest and the brightest neighbour, hardly at all at edges that are strong already, and never beyond their colours by more than a little
  let n1 = textureSampleLevel(src, sLinear, uv + vec2f(px.x, 0.0), 0.0).rgb; let n2 = textureSampleLevel(src, sLinear, uv - vec2f(px.x, 0.0), 0.0).rgb; let n3 = textureSampleLevel(src, sLinear, uv + vec2f(0.0, px.y), 0.0).rgb; let n4 = textureSampleLevel(src, sLinear, uv - vec2f(0.0, px.y), 0.0).rgb;
  let least = min(c, min(min(n1, n2), min(n3, n4))); let most = max(c, max(max(n1, n2), max(n3, n4))); let d0 = luma(least) * frame.lens.w; let d1 = luma(most) * frame.lens.w; let room = sqrt(sat(min(d0 / (1.0 + d0), 1.0 / (1.0 + d1)) * (1.0 + d1) / max(d1, 1e-4)));
  c = clamp(c + (c - (n1 + n2 + n3 + n4) * 0.25) * room * o.z * (1.0 + 0.5 * sat(frame.outRes.x * frame.res.z - 1.0)), least * 0.92, most * 1.08);
  let bl = textureSampleLevel(bloomTex, sLinear, uv, 0.0).rgb; c = mix(c, bl * vec3f(1.04, 0.99, 0.95), 0.042) + bl * vec3f(0.009, 0.005, 0.0025) + flare(uv, i.sun);
  c *= frame.lens.w * (1.0 - o.w * smoothstep(0.25, 1.05, length(q * vec2f(1.18, 1.0)) * 1.35));
  // grade: cool deep shadows, warm lights, highlights run towards white as film does
  let l = luma(c); c = max(mix(vec3f(l), c, 1.10), vec3f(0.0)); c *= mix(vec3f(0.95, 1.0, 1.07), vec3f(1.035, 1.0, 0.955), smoothstep(0.02, 0.5, l)); let avg = (c.r + c.g + c.b) / 3.0; c = mix(c, vec3f(avg), 0.10 + select(${EVENING.white.toFixed(3)}, 0.22, frame.night.x > 0.5) * smoothstep(0.7, 4.0, avg));
  c = film(c); c = mix(vec3f(luma(c)), c, 1.09); c = max(c, vec3f(0.0)) * o.x;
  var s = select(1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055, c * 12.92, c <= vec3f(0.0031308));
  let bn = textureLoad(blueNoise, vec2i((vec2u(i.pos.xy) + vec2u(u32(frame.lens.z) * 53u, u32(frame.lens.z) * 31u)) & vec2u(127u)), 0).rg - 0.5; let y = luma(s); s += (bn.x * o.y * (0.35 + 0.65 * (1.0 - sq(2.0 * y - 1.0))) + bn.y / 255.0);
  return vec4f(s, 1.0);
}`;
