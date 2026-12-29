import { describe, expect, it } from 'vitest';
import { existsSync, readFileSync } from 'node:fs';
import { CAR_VOICES, MOVERS, PLACE, RIDE, RIDER_VOICES, kernels } from '../../src/audio/dsp.ts';
import { workletSource } from '../../src/audio/worklet.ts';

const SR = 48000, N = 128, K = kernels(SR, CAR_VOICES, RIDER_VOICES), H = kernels(SR / 2, CAR_VOICES, RIDER_VOICES, 0.5);      // full rate and half rate, as in the worklet
type Kind = 'ride' | 'movers' | 'place';
const NAMES = { ride: RIDE, movers: MOVERS, place: PLACE }, CH = { ride: 4, movers: 2, place: 2 };

/** Renders with fixed or moving values and returns what matters. */
function run(kind: Kind, seconds: number, set: (t: number) => Record<string, number>, seed = 1) {
  const voice = (kind === 'ride' ? K : H)[kind](seed), names = NAMES[kind], out = Array.from({ length: CH[kind] }, () => new Float32Array(N)), p = new Float32Array(names.length), all: Float32Array[] = [];
  let peak = 0, sum = 0, dc = 0, bad = 0;
  for (let i = 0; i < seconds * SR; i += N) {
    const v = set(i / SR); names.forEach((k, j) => { p[j] = v[k] ?? (k === 'rate' ? 1 : 0); }); voice(out, N, p);
    for (const c of out) for (const x of c) { if (!Number.isFinite(x)) bad++; const a = Math.abs(x); if (a > peak) peak = a; sum += x * x; dc += x; }
    all.push(Float32Array.from(out[0]));
  }
  const n = Math.ceil(seconds * SR / N) * N * CH[kind], left = new Float32Array(all.length * N); all.forEach((b, i) => left.set(b, i * N));
  return { peak, rms: Math.sqrt(sum / n), dc: Math.abs(dc / n), bad, left };
}
const db = (x: number) => 20 * Math.log10(x + 1e-12);

describe('ride kernel', () => {
  it('is silent at rest and louder with speed', () => {
    expect(run('ride', 1, () => ({ contact: 1, asphalt: 1 })).rms).toBeLessThan(1e-4);
    const [a, b] = [8, 24].map(speed => run('ride', 2, () => ({ speed, contact: 1, asphalt: 1, rough: .3 })).rms); expect(db(b / a)).toBeGreaterThan(8); expect(db(b / a)).toBeLessThan(22);
  });
  it('stays finite, bounded and free of DC on every surface and through every change', () => {
    const surfaces = ['asphalt', 'gravel', 'grass', 'concrete'];
    const r = run('ride', 8, t => ({ speed: 27 * Math.abs(Math.sin(t)), [surfaces[Math.floor(t * 3) % 4]]: 1, rough: 1, contact: t % 1 < .9 ? 1 : 0, slide: t % 2 > 1.2 ? 1 : 0, angle: 1.5 * Math.sin(t * 3), lean: Math.sin(t * 2), glove: t % 3 > 2 ? 1 : 0, wind: 1, windHz: 1200, buffet: 1.3, windPan: Math.sin(t), flap: .12 }));
    expect(r.bad).toBe(0); expect(r.peak).toBeLessThan(8); expect(r.dc).toBeLessThan(2e-3);
  });
  it('howls between 400 and 1700 Hz in a slide', () => {
    const { left } = run('ride', 2, t => ({ speed: 17, asphalt: 1, contact: 1, rough: .2, slide: Math.min(1, t * 4) * .85, angle: .9 })), goertzel = (hz: number) => { let s = 0; const from = SR, len = 4096; for (let b = 0; b < 8; b++) { let re = 0, im = 0; for (let i = 0; i < len; i++) { const w = .5 - .5 * Math.cos(2 * Math.PI * i / len), x = left[from + b * len + i] * w, a = 2 * Math.PI * hz * i / SR; re += x * Math.cos(a); im += x * Math.sin(a); } s += re * re + im * im; } return s; };
    let band = 0, low = 0; for (let f = 420; f < 1700; f += 12) band += goertzel(f); for (let f = 60; f < 340; f += 12) low += goertzel(f); expect(band).toBeGreaterThan(low * 2);
  });
});

describe('movers and place', () => {
  it('play nothing without gain and stay in bounds with all voices', () => {
    expect(run('movers', .5, () => ({})).peak).toBe(0);
    const v: Record<string, number> = {}; for (let i = 0; i < CAR_VOICES; i++) Object.assign(v, { [`c${i}gain`]: .7, [`c${i}pan`]: i / 2 - .7, [`c${i}doppler`]: 1.1, [`c${i}dist`]: 5, [`c${i}speed`]: 18, [`c${i}kind`]: i % 3, [`c${i}horn`]: i === 1 ? 1 : 0 });
    for (let i = 0; i < RIDER_VOICES; i++) Object.assign(v, { [`r${i}gain`]: .7, [`r${i}pan`]: 0, [`r${i}doppler`]: .95, [`r${i}dist`]: 4, [`r${i}speed`]: 17, [`r${i}slide`]: i / 3 });
    const r = run('movers', 2, () => v); expect(r.bad).toBe(0); expect(r.peak).toBeGreaterThan(.05); expect(r.peak).toBeLessThan(8); expect(r.dc).toBeLessThan(.01 * r.rms);
  });
  it('gives every kind of car its own engine from the first moment, also on a voice that was used before', () => {
    const start = (kind: number) => run('movers', 1.2, t => ({ c0gain: t < .4 || t > .6 ? .7 : 0, c0doppler: 1, c0dist: 4, c0speed: 6, c0kind: t < .6 ? 0 : kind })).left.slice(.7 * SR);
    const [a, b, c] = [0, 1, 2].map(start), far = (x: Float32Array, y: Float32Array) => { let d = 0, e = 0; for (let i = 0; i < x.length; i++) { d += (x[i] - y[i]) ** 2; e += x[i] ** 2; } return d / e; };
    expect(far(a, start(0))).toBe(0); for (const [x, y] of [[a, b], [a, c], [b, c]]) expect(far(x, y)).toBeGreaterThan(.2);
  });
  it('lets the sea come nearer', () => { const [far, near] = [.25, 1].map(sea => run('place', 6, () => ({ sea })).rms); expect(db(near / far)).toBeGreaterThan(8); });
});

describe('slow motion', () => {
  it('lowers a tone by the rate and returns to full speed without a click', () => {
    const horn = (rate: (t: number) => number) => run('movers', 1.2, t => ({ rate: rate(t), c0gain: 1, c0doppler: 1, c0dist: 3, c0speed: 0, c0horn: 1 })).left;
    const zero = (x: Float32Array) => { let n = 0, s = 0; for (const v of x) { s += (v - s) * .05; if ((s > 0) !== (n % 2 > 0)) n++; } return n; };
    expect(zero(horn(() => .5)) / zero(horn(() => 1))).toBeGreaterThan(.4); expect(zero(horn(() => .5)) / zero(horn(() => 1))).toBeLessThan(.62);
    const x = horn(t => (t > .3 && t < .7 ? .45 : 1)), step = (a: number, b: number) => { let m = 0; for (let i = a; i < b; i++) m = Math.max(m, Math.abs(x[i] - x[i - 1])); return m; };
    expect(step(Math.round(.69 * SR), Math.round(.72 * SR))).toBeLessThan(step(Math.round(.1 * SR), Math.round(.29 * SR)) * 1.25);
  });
});

describe('the thread of the sound', () => {
  it('gets next to nothing for its collector, which would make it wait', async () => {
    const { PerformanceObserver } = await import('node:perf_hooks'), play = (kind: Kind, v: Record<string, number>) => { const voice = (kind === 'ride' ? K : H)[kind](9), out = Array.from({ length: CH[kind] }, () => new Float32Array(N)), p = Float32Array.from(NAMES[kind], k => v[k] ?? (k === 'rate' ? 1 : 0)); return (n: number) => { for (let i = 0; i < n; i++) voice(out, N, p); }; };
    const all = [play('ride', { speed: 18, asphalt: 1, rough: .3, contact: 1, slide: .8, angle: .9, wind: .4, windHz: 900, buffet: .5, flap: .05 }), play('movers', { c0gain: .3, c0doppler: 1, c0dist: 9, c0speed: 16, r0gain: .3, r0doppler: 1, r0dist: 8, r0speed: 16, r0slide: .7 }), play('place', { speed: 18, sea: .8, field: .5 })];
    const rest = () => new Promise(r => setTimeout(r, 30)); for (let i = 0; i < 12; i++) { for (const f of all) f(300); await rest(); }                    // until the compiler has got to it
    let waits = 0; const o = new PerformanceObserver(l => { waits += l.getEntries().length; }); o.observe({ entryTypes: ['gc'] }); for (let i = 0; i < 10; i++) { for (const f of all) f(375); await rest(); } o.disconnect(); expect(waits).toBeLessThan(30);          // ten seconds of sound: ten times, and eighty times when the filters answer sample by sample
  });
});

describe('limiter', () => {
  it('never lets a sample over the ceiling and leaves quiet sound alone', () => {
    const lim = K.limiter(.8), a = [new Float32Array(N), new Float32Array(N)], b = [new Float32Array(N), new Float32Array(N)]; let s = 7; const rnd = () => (s = (s * 16807) % 2147483647) / 1073741824 - 1; let top = 0;
    for (let k = 0; k < 4000; k++) { const loud = k % 50 < 6 ? 9 : .3; for (let i = 0; i < N; i++) { a[0][i] = rnd() * loud; a[1][i] = rnd() * .2; } lim(a, b, N); for (const c of b) for (const x of c) top = Math.max(top, Math.abs(x)); }
    expect(top).toBeLessThanOrEqual(.8 + 1e-6); expect(top).toBeGreaterThan(.6);
    const q = K.limiter(.8), input: number[] = [], output: number[] = []; for (let k = 0; k < 20; k++) { for (let i = 0; i < N; i++) { a[0][i] = a[1][i] = .5 * Math.sin((k * N + i) * .05); input.push(a[0][i]); } q(a, b, N); output.push(...b[0]); }
    for (let i = 192; i < output.length; i++) expect(output[i]).toBeCloseTo(input[i - 192], 5);
  });
});

describe('worklet source', () => {
  /** Runs a worklet file the way a browser would and returns its processors. */
  const load = (source: string) => { const made: Record<string, new (o: object) => { process(i: Float32Array[][], o: Float32Array[][]): boolean; port: { onmessage(e: object): void } }> = {}; class Base { port = { onmessage: null as ((e: object) => void) | null }; } new Function('sampleRate', 'AudioWorkletProcessor', 'registerProcessor', source)(SR, Base, (n: string, c: never) => { made[n] = c; }); return made; };
  const play = (made: ReturnType<typeof load>) => { const p = new made['dk-ride']({ processorOptions: { seed: 5, values: new Float32Array(RIDE.length) } }), v = Float32Array.from(RIDE, k => ({ rate: 1, speed: 18, asphalt: 1, contact: 1, rough: .3, slide: .6, angle: .8, wind: .5, windHz: 900 } as Record<string, number>)[k] ?? 0), out = [0, 1].map(() => [new Float32Array(N), new Float32Array(N)]); p.port.onmessage({ data: { ride: v } }); for (let i = 0; i < 60; i++) expect(p.process([], out)).toBe(true); return Array.from(out[0][0]); };
  it('stands on its own', () => { const made = load(workletSource()); expect(Object.keys(made).sort()).toEqual(['dk-limit', 'dk-movers', 'dk-place', 'dk-ride']); expect(Math.max(...play(made).map(Math.abs))).toBeGreaterThan(.001); });
  const file = new URL('../../public/assets/audio/worklet.js', import.meta.url);
  it.runIf(existsSync(file))('is the same as the file for strict pages (else run art/audio/worklet.mjs)', () => expect(play(load(readFileSync(file, 'utf8')))).toEqual(play(load(workletSource()))));
});
