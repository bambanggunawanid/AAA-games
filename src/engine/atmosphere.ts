/** Clear-sky light for a fixed sun, computed once on the CPU: Rayleigh, Mie, ozone, with multiple scattering after Hillaire (2020). */
import { type V3, v3, clamp } from './math.ts';

const R0 = 6360, R1 = 6460;                                     // km
const RAY = [5.802e-3, 13.558e-3, 33.1e-3], OZ = [0.4e-3, 1.1e-3, 0.05e-3];
export const SKY_W = 160, SKY_H = 256;
/** Two-term scattering loses energy at a low sun; this brings diffuse light to the measured share of about a sixth of the direct beam. */
const BOOST = 2.6;

export interface SkyData {
  lut: Float32Array;             // SKY_W x SKY_H x rgba, radiance; parameters as in skyUv() of the shaders
  sunE: V3;                      // direct sunlight at the ground on a surface facing it
  cloudE: V3;                    // the same 7 km up, for lighting clouds
  sh: Float32Array;              // 9 x rgb, sky irradiance / pi
  zenithE: V3;                   // sky light on flat ground
  fogBeta: V3;                   // 1/m
}

export function computeSky(sun: V3, o: { haze?: number; brightness?: number } = {}): SkyData { const w = skyInPieces(sun, o); for (;;) { const r = w.next(); if (r.done) return r.value; } }
/** The same as work that can be put down after every few milliseconds. */
export function* skyInPieces(sun: V3, o: { haze?: number; brightness?: number } = {}): Generator<void, SkyData> {
  const haze = o.haze ?? 2.2, mieS = 3.996e-3 * haze, mieA = 0.44e-3 * haze, g = 0.8;
  const ext = (h: number, out: number[]) => {
    const r = Math.exp(-h / 8), m = Math.exp(-h / 1.2), z = Math.max(0, 1 - Math.abs(h - 25) / 15);
    for (let c = 0; c < 3; c++) out[c] = RAY[c] * r + (mieS + mieA) * m + OZ[c] * z; return out;
  };
  const toTop = (r: number, mu: number) => -r * mu + Math.sqrt(Math.max(0, r * r * (mu * mu - 1) + R1 * R1));
  const toGround = (r: number, mu: number) => { const d = r * r * (mu * mu - 1) + R0 * R0; return mu < 0 && d >= 0 ? -r * mu - Math.sqrt(d) : -1; };

  // transmittance to space
  const TW = 128, TH = 48, trans = new Float32Array(TW * TH * 3), e = [0, 0, 0];
  for (let j = 0; j < TH; j++, yield) for (let i = 0; i < TW; i++) {
    const h = (j / (TH - 1)) ** 2 * (R1 - R0), a = i / (TW - 1) * 2 - 1, mu = Math.sign(a) * a * a, r = R0 + h, L = toTop(r, mu), od = [0, 0, 0], N = 40;
    if (toGround(r, mu) > 0) continue;
    for (let k = 0; k < N; k++) { const t = ((k + 0.5) / N) ** 2 * L, dt = (((k + 1) / N) ** 2 - (k / N) ** 2) * L; ext(Math.sqrt(r * r + t * t + 2 * r * t * mu) - R0, e); for (let c = 0; c < 3; c++) od[c] += e[c] * dt; }
    for (let c = 0; c < 3; c++) trans[(j * TW + i) * 3 + c] = Math.exp(-od[c]);
  }
  const T = (h: number, mu: number, out: number[]) => {
    const x = (Math.sign(mu) * Math.sqrt(Math.abs(mu)) * 0.5 + 0.5) * (TW - 1), y = Math.sqrt(clamp(h / (R1 - R0), 0, 1)) * (TH - 1);
    const i = Math.min(TW - 2, Math.floor(x)), j = Math.min(TH - 2, Math.floor(y)), u = x - i, v = y - j, q = (j * TW + i) * 3;
    for (let c = 0; c < 3; c++) out[c] = (trans[q + c] * (1 - u) + trans[q + 3 + c] * u) * (1 - v) + (trans[q + TW * 3 + c] * (1 - u) + trans[q + TW * 3 + 3 + c] * u) * v;
    return out;
  };

  // light scattered more than once, as an isotropic source per unit of sunlight
  const MW = 20, MH = 16, multi = new Float32Array(MW * MH * 3), t3 = [0, 0, 0];
  for (let j = 0; j < MH; j++) for (let i = 0; i < MW; i++, yield) {
    const mus = i / (MW - 1) * 2 - 1, h = 0.01 + (j / (MH - 1)) ** 2 * 60, r = R0 + h, L2 = [0, 0, 0], F = [0, 0, 0], ND = 48;
    for (let d = 0; d < ND; d++) {
      const z = 1 - 2 * (d + 0.5) / ND, ph = d * 2.399963, s = Math.sqrt(1 - z * z), cs = s * Math.cos(ph) * Math.sqrt(1 - mus * mus) + z * mus;
      const gr = toGround(r, z), L = gr > 0 ? gr : toTop(r, z), N = 16, tr = [1, 1, 1];
      for (let k = 0; k < N; k++) {
        const t = (k + 0.4) / N * L, dt = L / N, rr = Math.sqrt(r * r + t * t + 2 * r * t * z), hh = rr - R0, ms = (r * mus + t * cs) / rr;
        ext(hh, e); T(hh, ms, t3); const er = Math.exp(-hh / 8), em = Math.exp(-hh / 1.2);
        for (let c = 0; c < 3; c++) { const sc = RAY[c] * er + mieS * em, st = Math.exp(-e[c] * dt), w = tr[c] * (1 - st) / Math.max(e[c], 1e-9); L2[c] += w * sc * t3[c] / (4 * Math.PI); F[c] += w * sc; tr[c] *= st; }
      }
      if (gr > 0) { const rr = R0, ms = (r * mus + gr * cs) / rr; if (ms > 0) { T(0, ms, t3); for (let c = 0; c < 3; c++) L2[c] += tr[c] * t3[c] * ms * 0.2 / Math.PI; } }
    }
    for (let c = 0; c < 3; c++) multi[(j * MW + i) * 3 + c] = (L2[c] / ND) / (1 - Math.min(0.95, F[c] / ND));
  }
  const M = (h: number, mus: number, out: number[]) => {
    const x = (mus * 0.5 + 0.5) * (MW - 1), y = Math.sqrt(clamp(h / 60, 0, 1)) * (MH - 1), i = Math.min(MW - 2, Math.floor(x)), j = Math.min(MH - 2, Math.floor(y)), u = x - i, v = y - j, q = (j * MW + i) * 3;
    for (let c = 0; c < 3; c++) out[c] = (multi[q + c] * (1 - u) + multi[q + 3 + c] * u) * (1 - v) + (multi[q + MW * 3 + c] * (1 - u) + multi[q + MW * 3 + 3 + c] * u) * v;
    return out;
  };

  // sunlight at the ground sets the scale: luminance of `sunE` becomes `brightness`
  const tint = [1.05, 1, 0.93], tg = T(0.12, sun[1], [0, 0, 0]), lum = tg[0] * tint[0] * 0.2126 + tg[1] * tint[1] * 0.7152 + tg[2] * tint[2] * 0.0722;
  const E0 = tint.map(x => x * (o.brightness ?? 2.6) / lum), hc = T(7, sun[1], [0, 0, 0]);
  const radiance = (dir: V3, out: number[]) => {
    const h0 = 0.12, r = R0 + h0, mu = dir[1], gr = toGround(r, mu), L = gr > 0 ? gr : toTop(r, mu), N = 48, cs = v3.dot(dir, sun), tr = [1, 1, 1], m3 = [0, 0, 0], ts = [0, 0, 0];
    const pr = 3 / (16 * Math.PI) * (1 + cs * cs), k = 1 + g * g - 2 * g * cs, pm = 3 / (8 * Math.PI) * (1 - g * g) * (1 + cs * cs) / ((2 + g * g) * k * Math.sqrt(k));
    out[0] = out[1] = out[2] = 0;
    for (let i = 0; i < N; i++) {
      const a = (i / N) ** 2 * L, b = ((i + 1) / N) ** 2 * L, t = a + (b - a) * 0.45, dt = b - a, rr = Math.sqrt(r * r + t * t + 2 * r * t * mu), hh = Math.max(0, rr - R0), ms = (r * sun[1] + t * cs) / rr;
      ext(hh, e); T(hh, ms, ts); M(hh, ms, m3); const er = Math.exp(-hh / 8), em = Math.exp(-hh / 1.2);
      for (let c = 0; c < 3; c++) {
        const sr = RAY[c] * er, sm = mieS * em, st = Math.exp(-e[c] * dt), w = tr[c] * (1 - st) / Math.max(e[c], 1e-9);
        out[c] += w * ((sr * pr * 1.35 + sm * pm) * ts[c] + (sr + sm) * m3[c] * BOOST) * E0[c]; tr[c] *= st;
      }
    }
    // real evening air has no green band above the horizon: aerosols and high cloud wash it out
    const mid = (out[0] + out[2]) * 0.5, over = out[1] - mid * 1.02; if (over > 0) { out[1] -= over * 0.55; out[0] += over * 0.16; out[2] += over * 0.12; }
    return out;
  };

  const lut = new Float32Array(SKY_W * SKY_H * 4), hs = v3.norm([sun[0], 0, sun[2]]), side: V3 = [-hs[2], 0, hs[0]], L = [0, 0, 0];
  for (let j = 0; j < SKY_H; j++, yield) for (let i = 0; i < SKY_W; i++) { if (i % 16 === 15) yield;
    const az = ((i + 0.5) / SKY_W) ** 2 * Math.PI, w = ((j + 0.5) / SKY_H) * 2 - 1, el = Math.sign(w) * w * w * Math.PI / 2;
    radiance(v3.add(v3.mul(v3.add(v3.mul(hs, Math.cos(az)), v3.mul(side, Math.sin(az))), Math.cos(el)), [0, Math.sin(el), 0]), L);
    const q = (j * SKY_W + i) * 4; lut[q] = L[0]; lut[q + 1] = L[1]; lut[q + 2] = L[2]; lut[q + 3] = 1;
  }

  // project the upper half of the sky onto spherical harmonics
  const c = new Float32Array(27), zen: V3 = [0, 0, 0], NA = 48, NE = 24;
  for (let j = 0; j < NE; j++, yield) for (let i = 0; i < NA; i++) { if (i % 16 === 15) yield;
    const y = (j + 0.5) / NE, s = Math.sqrt(1 - y * y), a = (i + 0.5) / NA * 2 * Math.PI, d: V3 = [s * Math.cos(a), y, s * Math.sin(a)]; radiance(d, L);
    const dw = 2 * Math.PI / (NA * NE), [X, Y, Z] = d, b = [0.282095, 0.488603 * Y, 0.488603 * Z, 0.488603 * X, 1.092548 * X * Y, 1.092548 * Y * Z, 0.315392 * (3 * Z * Z - 1), 1.092548 * X * Z, 0.546274 * (X * X - Y * Y)];
    for (let k = 0; k < 9; k++) for (let q = 0; q < 3; q++) c[k * 3 + q] += L[q] * b[k] * dw;
    for (let q = 0; q < 3; q++) zen[q] += L[q] * y * dw;
  }
  const norm = [0.282095, 0.325735, 0.325735, 0.325735, 0.273137, 0.273137, 0.078848, 0.273137, 0.136569];
  for (let k = 0; k < 9; k++) for (let q = 0; q < 3; q++) c[k * 3 + q] *= norm[k];
  return {
    lut, sh: c, zenithE: zen, sunE: [tg[0] * E0[0], tg[1] * E0[1], tg[2] * E0[2]], cloudE: [hc[0] * E0[0], hc[1] * E0[1], hc[2] * E0[2]],
    fogBeta: [0, 1, 2].map(i => (RAY[i] + mieS + mieA) * 1e-3) as V3,
  };
}

const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer);
export function half(x: number): number {
  f32[0] = x; const b = u32[0], s = (b >>> 16) & 0x8000, e = ((b >>> 23) & 255) - 112, m = b & 0x7fffff;
  if (e <= 0) return e < -10 ? s : s | (((m | 0x800000) >> (1 - e)) + 0x1000) >> 13;
  return e >= 31 ? s | 0x7bff : s | (e << 10) + ((m + 0x1000) >> 13);
}
export const halves = (a: ArrayLike<number>) => { const o = new Uint16Array(a.length); for (let i = 0; i < o.length; i++) o[i] = half(a[i]); return o; };

/* ---------- skies that were worked out before ---------- */

/** Working out a sky takes a computer half a second and a phone two or three, and there are only two of them. tools/bake-sky.mjs writes both into world/sky.png: three colours of sixteen bits, no picture of anything.
 *  For each sky one row with what it was made for and its few numbers, then the rows of `lut` in steps of 1/2500 of an octave, which is finer than what the card keeps of them. */
const HEAD = 43, DARKEST = -16, STEPS = 65534 / 26;
export function packSkies(list: readonly { sun: V3; haze: number; sky: SkyData }[]): Uint16Array {
  const row = SKY_W * 3, o = new Uint16Array(list.length * (SKY_H + 1) * row); list.forEach(({ sun, haze, sky: s }, n) => {
    const at = n * (SKY_H + 1) * row; o.set(new Uint16Array(Float32Array.from([...sun, haze, ...s.sh, ...s.zenithE, ...s.sunE, ...s.cloudE, ...s.fogBeta]).buffer), at);
    for (let i = 0; i < SKY_W * SKY_H; i++) for (let c = 0; c < 3; c++) { const x = s.lut[i * 4 + c]; o[at + row + i * 3 + c] = x > 0 ? 1 + Math.round(clamp((Math.log2(x) - DARKEST) * STEPS, 0, 65534)) : 0; }
  }); return o;
}
/** The sky for this sun and this haze, or null if the file holds none: then somebody has changed the evening and it has to be worked out. */
export function openSky(p: { w: number; h: number; ch: number; data: Uint8Array | Uint16Array }, sun: V3, haze: number): SkyData | null {
  const row = SKY_W * 3, d = p.data; if (p.w !== SKY_W || p.ch !== 3 || !(d instanceof Uint16Array)) return null;
  for (let at = 0; at + (SKY_H + 1) * row <= d.length; at += (SKY_H + 1) * row) {
    const h = new Float32Array(d.slice(at, at + HEAD * 2).buffer), three = (k: number): V3 => [h[k], h[k + 1], h[k + 2]]; if (![...sun, haze].every((x, i) => Math.abs(x - h[i]) < 1e-5)) continue;
    const lut = new Float32Array(SKY_W * SKY_H * 4); for (let i = 0; i < SKY_W * SKY_H; i++) { for (let c = 0; c < 3; c++) { const v = d[at + row + i * 3 + c]; lut[i * 4 + c] = v ? 2 ** ((v - 1) / STEPS + DARKEST) : 0; } lut[i * 4 + 3] = 1; }
    return { lut, sh: h.slice(4, 31), zenithE: three(31), sunE: three(34), cloudE: three(37), fogBeta: three(40) };
  } return null;
}
