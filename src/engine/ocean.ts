/** The sea: a fan of rings around the camera out to the horizon, swell in the geometry, chop from filtered slope maps, surf at the shore. */
import { T, U, bind, buffer, generateMips, layout, mipCount, shader, write } from './gpu.ts';
import type { FrameContext, Layer, Shared } from './engine.ts';
import { FRAME, MATHS, SKY } from './wgsl/common.ts';
import { BLENDED, DEPTH } from './wgsl/gbuffer.ts';
import { HEIGHT } from './terrain.ts';
import { SEEN, TRACE } from './wgsl/light.ts';
import { halves } from './atmosphere.ts';
import { EVENING } from './evening.ts';
import { rng } from './math.ts';
import { NEAR, NEAR_N } from './land.ts';

const REACH = 90000, FIRST = 0.6, N = 256;

const CODE = (RINGS: number, SPOKES: number, lite: boolean) => /* wgsl */`${FRAME}${MATHS}
struct View { viewProj: mat4x4f, opts: vec4f }
@group(1) @binding(0) var<uniform> view: View;
@group(2) @binding(0) var<uniform> fan: array<vec4f, 18>;           // 0: middle angle, half angle; 1: count of stacks, in the light way also how far away the water begins; 2..: stack x, z, radius
@group(2) @binding(1) var slopes: texture_2d<f32>;
@group(2) @binding(2) var skyPano: texture_2d<f32>;
@group(2) @binding(3) var skyLut: texture_2d<f32>;
@group(2) @binding(4) var sunvisTex: texture_2d<f32>;
@group(2) @binding(5) var heightTex: texture_2d<f32>;
@group(2) @binding(6) var farTex: texture_2d<f32>;
@group(2) @binding(7) var volTex: texture_2d<f32>;
${lite ? '' : '@group(2) @binding(8) var behind: texture_depth_2d;\n@group(2) @binding(9) var last: texture_2d<f32>;'}
const NEAR = 4096.0; const NEAR_N = 2048.0; const FAR = 32768.0; const FAR_N = 1024.0;
${SKY.replace(/fn cloudUv[^\n]*\n/, '')}${HEIGHT}
struct Wave { d: vec2f, k: f32, a: f32, w: f32 }
// angle to the wind, length, height
const SEA = array<vec3f, 7>(vec3f(0.02, 83.0, 0.42), vec3f(0.34, 51.0, 0.25), vec3f(-0.29, 33.0, 0.17), vec3f(0.62, 21.0, 0.105), vec3f(-0.71, 13.5, 0.066), vec3f(0.18, 8.7, 0.041), vec3f(-1.1, 5.6, 0.024));
fn wave(i: i32) -> Wave { let s = SEA[i]; let k = 6.2831853 / s.y; return Wave(rot2(frame.wind.xy, s.x), k, s.z, sqrt(9.81 * k)); }
fn seaFloor(x: vec2f) -> f32 { if (isNear(x)) { return hNear(x, 0); } return hFar(x, 0); }
struct VO { @builtin(position) pos: vec4f, @location(0) wp: vec3f, @location(1) at: vec2f, @location(2) prev: vec4f, @location(3) floor_: f32 }

fn swell(x: vec2f, t: f32, step: f32, calm: f32) -> vec3f {
  var o = vec3f(0.0);
  for (var i = 0; i < 6; i++) { let w = wave(i); let a = w.a * calm * smoothstep(step * 2.2, step * 4.5, 6.2831853 / w.k); if (a <= 0.0) { continue; } let ph = w.k * dot(w.d, x) - w.w * t; o += vec3f(w.d.x * cos(ph) * a * 0.75, sin(ph) * a, w.d.y * cos(ph) * a * 0.75); }
  return o;
}
@vertex fn vs(@builtin(vertex_index) v: u32) -> VO {
  let ring = v / ${SPOKES + 1}u; let spoke = v % ${SPOKES + 1}u; ${lite ? `let u = f32(max(ring, 1u) - 1u) / ${RINGS - 1}.0; let r = select(fan[1].y * pow(${REACH}.0 / fan[1].y, u), 0.0, ring == 0u);` : `let u = f32(ring) / ${RINGS}.0; let r = ${FIRST} * (pow(${(REACH / FIRST).toFixed(1)}, u) - 1.0) * step(0.5, f32(ring));`}
  let a = fan[0].x + (f32(spoke) / ${SPOKES}.0 * 2.0 - 1.0) * fan[0].y; let x = frame.cam.xz + vec2f(sin(a), -cos(a)) * r; let step_ = max(r * ${lite ? `(pow(${REACH}.0 / fan[1].y, ${(1 / (RINGS - 1)).toFixed(5)}) - 1.0)` : (Math.pow(REACH / FIRST, 1 / RINGS) - 1).toFixed(3)}, r * fan[0].y * 2.0 / ${SPOKES}.0);
  let bed = seaFloor(x); let calm = 0.12 + 0.88 * smoothstep(0.3, 7.0, -bed); let run = 0.16 * sin(frame.sun.w * 0.55 + vnoise(x / 30.0) * 5.0) * smoothstep(-2.5, 0.0, bed);
  let p = vec3f(x.x, run, x.y) + swell(x, frame.sun.w, step_, calm); let q = vec3f(x.x, run, x.y) + swell(x, frame.sunE.w, step_, calm);
  return VO(view.viewProj * vec4f(p, 1.0), p, x, frame.prevViewProj * vec4f(q, 1.0), bed);
}
fn panoUv(d: vec3f) -> vec2f { return vec2f(atan2(d.x, -d.z) / (2.0 * PI) + 0.5, acos(clamp(d.y, -1.0, 1.0)) / PI); }
fn lambda(c: f32, s2: f32) -> f32 { let v = c / sqrt(max((1.0 - c * c) * 2.0 * s2, 1e-7)); return max(0.0, (exp(-v * v) - v * sqrt(PI) * (1.0 - tanh(1.2 * v) )) / (2.0 * v * sqrt(PI))); }
fn lace(x: vec2f, t: f32) -> f32 { // threads of foam
  let w = vec2f(vnoise(x * 0.7 + t * 0.12), vnoise(x * 0.7 + 9.0 - t * 0.1)) * 1.3; let a = abs(vnoise(x * 1.35 + w) - 0.5) * 2.0; let b = abs(vnoise(x * 3.1 + w * 2.0 + 4.0) - 0.5) * 2.0; return sat(1.0 - min(a * 1.35, b * 1.7 + 0.12));
}
${BLENDED}${lite ? '' : TRACE('behind', SEEN)}
@fragment fn fs(i: VO) -> Out {
  let t = frame.sun.w; let x = i.at; let toEye = frame.cam.xyz - i.wp; let dist = length(toEye); let V = toEye / dist; let S = frame.sun.xyz; let E = frame.sunE.rgb;
  let gx = dpdx(x); let gy = dpdy(x); let depth = max(0.0, i.wp.y - i.floor_); let calm = 0.12 + 0.88 * smoothstep(0.3, 7.0, depth);
  // slope of the surface, and how much of it is finer than a pixel
  var m = vec2f(0.0); var s2 = vec2f(0.0035);
  for (var k = 0; k < ${lite ? 5 : 7}; k++) {
    let w = wave(k); let ph = w.k * dot(w.d, x) - w.w * t; let f = w.k * max(abs(dot(w.d, gx)), abs(dot(w.d, gy))); let keep = exp(-f * f * 0.35); let g = w.a * w.k * calm * 1.15;
    m += w.d * cos(ph) * g * keep; s2 += w.d * w.d * g * g * 0.5 * (1.0 - keep * keep);
  }
  let W = frame.wind.xy; let gustiness = 0.72 + 0.6 * vnoise(x / 260.0 - W * t * 0.012) * (0.6 + 0.8 * vnoise(x / 71.0 + 3.0));
  let L = array<vec4f, 4>(vec4f(41.0, 0.10, 2.1, 0.95), vec4f(15.3, -0.35, 1.5, 0.95), vec4f(5.9, 0.42, 0.95, 0.85), vec4f(173.0, 0.0, 3.0, 0.55));  // tile, turn, drift, weight
  for (var k = 0; k < ${lite ? 2 : 4}; k++) {
    let l = L[${lite ? 'k * 2 + 1 - k' : 'k'}]; let c = cos(l.y); let s = sin(l.y); let r = mat2x2f(c, s, -s, c); let uv = r * (x - W * t * l.z) / l.x + f32(k) * 0.37;
    let q = textureSampleGrad(slopes, sAniso, uv, r * gx / l.x, r * gy / l.x); let g = l.w * gustiness * (0.35 + 0.65 * calm); let slope = transpose(r) * q.xy; m += slope * g; s2 += max(q.zw - q.xy * q.xy, vec2f(0.0)) * g * g;
  }
  let n = normalize(vec3f(-m.x, 1.0, -m.y)); let nv = clamp(dot(n, V), 0.012, 1.0); let var_ = (s2.x + s2.y) * 0.5; let sig = sqrt(var_);

  // sun glitter: chance that a facet mirrors the sun into the eye
  let H = normalize(S + V); let z = vec2f(-H.x, -H.z) / H.y - m; let prob = exp(-0.5 * (z.x * z.x / s2.x + z.y * z.y / s2.y)) / (2.0 * PI * sqrt(s2.x * s2.y));
  let fs_ = 0.02 + 0.98 * pow(1.0 - sat(dot(V, H)), 5.0); let hy = H.y * H.y; var vis = 1.0; let uvN = x / NEAR + 0.5; if (isNear(x)) { vis = textureSampleLevel(sunvisTex, sLinear, uvN, 0.0).r; }
  let nl = max(dot(n, S), 0.01); let blink = min(fs_ * prob / ((1.0 + lambda(nl, var_) + lambda(nv, var_)) * nv * hy * hy * 4.0), 60.0) * step(0.0, S.y);
  let glitter = E * vis * select(blink / (1.0 + blink / ${EVENING.glint.toFixed(2)}), blink * 0.10, frame.night.x > 0.5);                  // by day it stays gold and does not burn out

  // sky in the waves; steep views see the facets that lean towards the eye
  let F = 0.02 + 0.98 * pow(1.0 - nv, 5.0 * exp(-2.69 * sig)) / (1.0 + 22.7 * pow(sig, 1.5)); let nr = normalize(n + vec3f(V.x, 0.0, V.z) * sig * 0.9 * (1.0 - nv)); var R = reflect(-V, nr); R.y = max(R.y, 0.015 + sig * 0.25); R = normalize(R);
  var mirror = textureSampleLevel(skyPano, sLinear, panoUv(R), clamp(sig * 17.0, 0.0, 5.0)).rgb;
  ${lite ? '' : `// cliffs, rocks, the pier and the lamps on it
  if (frame.night.w > 0.0 && frame.lens.z >= 1.0 && F > 0.03 && dist < 900.0) { let seen = traced(i.wp + vec3f(0.0, 0.05 + 0.002 * dist, 0.0), R, 60.0 + dist * 0.6, clamp(sqrt(sig * 2.2), 0.1, 0.75), blueAt(i.pos.xy), i32(frame.night.w)); mirror = mix(mirror, seen.rgb, seen.a * smoothstep(900.0, 600.0, dist)); }`}

  // light coming back up out of the water
  let down = shIrradiance(vec3f(0.0, 1.0, 0.0)) * PI + E * vis * S.y * 0.9; let clear = exp(-vec3f(0.42, 0.105, 0.085) * depth * 1.9);
  let deep = vec3f(0.0035, 0.0165, 0.0215); let sand = vec3f(0.33, 0.27, 0.19); var body = down / PI * (deep * (1.0 - clear) + sand * clear * 0.55);
  let crest = sat(i.wp.y * 1.1 + 0.25) * pow(sat(dot(V, -normalize(vec3f(S.x, 0.0, S.z)))), 3.0) * (1.0 - abs(V.y)); body += E * vis * vec3f(0.010, 0.052, 0.040) * crest * (0.35 + 1.5 * sat(length(m) * 3.0));

  // surf rolls in, falls apart behind its front, and slides up the sand
  var foam = 0.0; let ruffle = vnoise(x / 17.0) * 0.55 + vnoise(x / 6.3 + 7.0) * 0.22; let ph = depth * 0.95 + t * 0.095 + ruffle; let front = fract(ph); let surf = smoothstep(2.9, 1.5, depth) * smoothstep(-0.02, 0.06, depth);
  let threads = lace(x * 0.75 - W * t * 0.2, t); foam += surf * (smoothstep(0.16, 0.0, front) * (0.65 + 0.5 * threads) + exp(-front * 3.6) * smoothstep(0.42, 0.9, threads) * 0.95); foam += smoothstep(0.30, 0.04, depth) * (0.25 + 0.6 * threads);
  for (var k = 0; k < i32(fan[1].x); k++) { let q = fan[k + 2]; let dd = distance(x, q.xy) - q.z; if (dd < 14.0) { foam += smoothstep(9.0 + 5.0 * sin(t * 0.7 + f32(k) * 2.0), -1.0, dd) * smoothstep(0.30, 0.8, threads + 0.25 * smoothstep(3.0, 0.0, dd)) * 0.9; } }
  let caps = smoothstep(0.80, 0.97, vnoise(x / 9.0 - W * t * 0.35) * 0.55 + vnoise(x / 47.0 + W * t * 0.05) * 0.5) * smoothstep(0.35, 0.8, threads) * smoothstep(900.0, 200.0, dist) * calm; foam += caps * 0.5;
  foam = sat(foam) * mix(1.0, 0.7, smoothstep(60.0, 600.0, dist)); let froth = vec3f(0.80, 0.82, 0.80) * (E * vis * (0.35 * nl + 0.10) + shIrradiance(n) * PI) / PI;

  var c = mix(body * (1.0 - F) + mirror * F + glitter, froth, foam); let see = max(max(1.0 - exp(-depth * 1.05 / max(0.25, V.y + 0.35)), F * smoothstep(0.0, 0.08, depth)), foam);
  c = applyAir(c, i.wp); let vol = textureSampleLevel(volTex, sLinear, i.pos.xy * frame.res.zw, 0.0); c = c * vol.a + vol.rgb * see;
  let shown = see * smoothstep(0.0, 0.05, depth + foam * 0.05); return put(vec4f(c * shown, shown), i.pos, i.prev);
}`;

export function createOcean(s: Shared): Layer {
  const { g } = s, lite = s.surface.lite, RINGS = lite ? 56 : Math.round(230 * s.quality.sea), SPOKES = lite ? 56 : Math.round(200 * s.quality.sea), l = layout(g, 'ocean', ['uniform', 'tex', 'tex', 'tex', 'tex', 'tex-uf', 'tex-uf', 'tex', ...(lite ? [] : ['depth', 'tex'] as const)], 1 | 2), module = shader(g, 'ocean', CODE(RINGS, SPOKES, lite));
  const pipe = g.device.createRenderPipeline({
    label: 'ocean', layout: g.device.createPipelineLayout({ bindGroupLayouts: [s.surface.layout, s.viewLayout, l] }), ...s.surface.samples(), vertex: { module, entryPoint: 'vs' }, primitive: { topology: 'triangle-list' },
    fragment: { module, entryPoint: 'fs', targets: s.surface.blended({ color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } }) },
    depthStencil: { format: DEPTH, depthCompare: 'greater-equal', depthWriteEnabled: true },
  });
  const R = SPOKES + 1, idx = new Uint32Array(RINGS * SPOKES * 6); let k = 0; for (let r = 0; r < RINGS; r++) for (let a = 0; a < SPOKES; a++) { const p = r * R + a, q = p + R; idx.set([p, q, p + 1, p + 1, q, q + 1], k); k += 6; }
  const ib = buffer(g, 'sea index', idx, U.index), fan = new Float32Array(72), fb = buffer(g, 'sea fan', fan.byteLength, U.uniform), slopes = slopeMap(s);
  const f = s.scene.instances.file, stacks: number[][] = []; for (let i = 0; i < f.count && stacks.length < (lite ? 6 : 16); i++) { const n = f.types[f.type[i]]; if (/^seastack/.test(n)) stacks.push([f.pos[i * 3] / 100, f.pos[i * 3 + 2] / 100, (s.lib.models.get(n)?.radius ?? 12) * 0.42 * f.scale[i] / 1000, 0]); }
  fan[4] = stacks.length; stacks.forEach((q, i) => fan.set(q, 8 + i * 4));
  let group: GPUBindGroup[]; const shore = lite ? awayFromSea(s.land) : null;
  return {
    resize(c) { group = [0, 1].map(k => bind(g, l, [fb, slopes, c.tex.pano, c.tex.skyLut, c.tex.sunvis, c.terrain.heightTex, c.terrain.farTex, c.targets.vol, ...(lite ? [] : [c.targets.behind, c.targets.hist[k]])], 'ocean')); },
    forward(p, c: FrameContext) {
      // only the part of the circle in view
      if (shore) { if (s.terrain.squares && !s.terrain.squares.water()) return; fan[5] = Math.max(FIRST, shore(c.eye[0], c.eye[2]) * 0.95); }                                    // none of it in the picture
      const v = c.viewProj, fx = v[3], fy = v[7], fz = v[11], flat = Math.hypot(fx, fz), steep = Math.abs(fy) / Math.max(flat, 1e-4), half = steep > 1.1 ? Math.PI : Math.min(Math.PI, Math.atan(Math.hypot(1.25 / Math.hypot(v[0], v[4], v[8]), steep * 0.9) * (1 + steep)) + 0.12);
      fan[0] = Math.atan2(fx, -fz); fan[1] = half; if (s.sight && !s.sight.sea(fan[0], half)) return;
      write(g, fb, 0, fan); p.setPipeline(pipe); p.setBindGroup(2, group[c.last]); p.setIndexBuffer(ib, 'uint32'); p.drawIndexed(idx.length);
    },
  };
}

/** How far the nearest water is at least, for any place: the light way spends no rings on what lies before it. Whole squares of 64 m; outside of the inner land nobody knows. */
export function awayFromSea(land: Pick<Shared['land'], 'near'>): (x: number, z: number) => number {
  const M = 64, by = NEAR_N / M, side = NEAR / M, d = new Float32Array(M * M).fill(1e9); for (let j = 0; j < NEAR_N; j++) for (let i = 0; i < NEAR_N; i++) if (land.near[j * NEAR_N + i] < 0.6) d[(j / by | 0) * M + (i / by | 0)] = 0;
  // two sweeps carry the distance over the squares; what lies beyond the edge counts as water
  const at = (i: number, j: number) => (i < 0 || j < 0 || i >= M || j >= M ? 0 : d[j * M + i]), take = (i: number, j: number, list: number[][]) => { for (const [a, b, l] of list) d[j * M + i] = Math.min(d[j * M + i], at(i + a, j + b) + l); }, R = Math.SQRT2;
  for (let j = 0; j < M; j++) for (let i = 0; i < M; i++) take(i, j, [[-1, 0, 1], [0, -1, 1], [-1, -1, R], [1, -1, R]]); for (let j = M - 1; j >= 0; j--) for (let i = M - 1; i >= 0; i--) take(i, j, [[1, 0, 1], [0, 1, 1], [1, 1, R], [-1, 1, R]]);
  return (x, z) => Math.max(0, at(Math.floor((x + NEAR / 2) / side), Math.floor((z + NEAR / 2) / side)) * 0.92 - R) * side;                                                       // the sweeps go a little too far round corners; and both places may lie at the edges of their squares
}

/** A tile of wind waves: slope x, slope y and their squares, so that each mip level knows both the mean slope and the spread it hides. */
function slopeMap({ g }: Shared): GPUTexture {
  const re = new Float64Array(N * N), im = new Float64Array(N * N), rnd = rng(77), gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(6.2831853 * rnd());
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    const kx = i < N / 2 ? i : i - N, ky = j < N / 2 ? j : j - N; if (ky < 0 || (ky === 0 && kx <= 0) || Math.abs(kx) === N / 2 || ky === N / 2) continue; const kk = Math.hypot(kx, ky); if (kk < 1.5 || kk > 105) continue;
    const c = kx / kk, amp = (0.18 + c * c * 0.82) / (kk * kk) * Math.exp(-((kk / 85) ** 2)), a = gauss() * amp, b = gauss() * amp;     // height, falling with the square of the wave number
    // slopes are i k h; both go through one transform as real and imaginary part
    const put = (p: number, q: number, hr: number, hi: number, x: number, y: number) => { const o = ((q + N) % N) * N + ((p + N) % N); const sxr = -x * hi, sxi = x * hr, syr = -y * hi, syi = y * hr; re[o] += sxr - syi; im[o] += sxi + syr; };
    put(kx, ky, a, b, kx, ky); put(-kx, -ky, a, -b, -kx, -ky);
  }
  const line = (at: number, step: number) => { // radix-2 in place
    for (let i = 1, j = 0; i < N; i++) { let bit = N >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; if (i < j) { const a = at + i * step, b = at + j * step; [re[a], re[b]] = [re[b], re[a]]; [im[a], im[b]] = [im[b], im[a]]; } }
    for (let len = 2; len <= N; len <<= 1) { const w = 2 * Math.PI / len; for (let i = 0; i < N; i += len) for (let k = 0; k < len / 2; k++) { const c = Math.cos(w * k), s = Math.sin(w * k), a = at + (i + k) * step, b = at + (i + k + len / 2) * step, x = re[b] * c - im[b] * s, y = re[b] * s + im[b] * c; re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y; } }
  };
  for (let j = 0; j < N; j++) line(j * N, 1); for (let i = 0; i < N; i++) line(i, N);
  let v = 0; for (let i = 0; i < N * N; i++) v += re[i] * re[i] + im[i] * im[i]; const k = 0.105 / Math.sqrt(v / (N * N) / 2), px = new Float32Array(N * N * 4);
  for (let i = 0; i < N * N; i++) { const x = re[i] * k, y = im[i] * k; px[i * 4] = x; px[i * 4 + 1] = y; px[i * 4 + 2] = x * x; px[i * 4 + 3] = y * y; }
  const t = g.device.createTexture({ label: 'wave slopes', size: [N, N], format: 'rgba16float', usage: T.sampled | T.copyDst | T.target, mipLevelCount: mipCount(N, N) }), h = halves(px);
  g.queue.writeTexture({ texture: t }, h.buffer as ArrayBuffer, { offset: h.byteOffset, bytesPerRow: N * 8, rowsPerImage: N }, [N, N]); generateMips(g, t); return t;
}
