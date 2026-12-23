/** For pages without AudioWorklet: the same kernels run once on this thread and their sound is kept as loops, which are then bent
 *  by pitch, level and filters.  Coarser than the real thing, but everything is there. */
import { CAR_VOICES, MOVERS, PLACE, RIDE, RIDER_VOICES, kernels, type Voice } from './dsp.ts';
import { calm, fader, type Desk } from './desk.ts';

export interface Synth { ride(v: Float32Array): void; movers(v: Float32Array): void; place(v: Float32Array): void; stop(): void }
const N = 128, C = 7, R = 6;

/** Renders a voice into a seamless loop, a few milliseconds at a time so that the page stays alive. */
async function bake(ctx: BaseAudioContext, voice: Voice, channels: number, pick: [number, number], names: string[], values: Record<string, number>, seconds: number): Promise<AudioBuffer> {
  const sr = ctx.sampleRate, n = Math.round(seconds * sr / N) * N, seam = Math.round(0.3 * sr / N) * N, skip = Math.round(0.4 * sr / N) * N, block = Array.from({ length: channels }, () => new Float32Array(N));
  const p = Float32Array.from(names, k => values[k] ?? (k === 'rate' ? 1 : 0)), b = ctx.createBuffer(2, n, sr), out = [b.getChannelData(0), b.getChannelData(1)];
  let t = performance.now();
  for (let i = -skip; i < n + seam; i += N) {
    voice(block, N, p);
    if (i >= 0) for (let c = 0; c < 2; c++) {
      const from = block[pick[c]];
      if (i < n) out[c].set(from, i);
      else for (let j = 0; j < N; j++) { const w = (i - n + j) / seam; out[c][i - n + j] = out[c][i - n + j] * Math.sin(w * Math.PI / 2) + from[j] * Math.cos(w * Math.PI / 2); }      // what follows the end fades into the beginning
    }
    if (performance.now() - t > 9) { await new Promise(r => setTimeout(r)); t = performance.now(); }
  }
  return b;
}

export async function createLoops(ctx: BaseAudioContext, desk: Desk): Promise<Synth> {
  const K = kernels(ctx.sampleRate, CAR_VOICES, RIDER_VOICES), V = 15, sources: AudioBufferSourceNode[] = [];
  const ride = (values: Record<string, number>, seconds: number, pick: [number, number] = [0, 1]) => bake(ctx, K.ride(3), 4, pick, RIDE, { contact: 1, rough: .3, ...values }, seconds);
  const road = await Promise.all(['asphalt', 'gravel', 'grass', 'concrete'].map(s => ride({ speed: V, [s]: 1 }, 4)));
  const howl = await ride({ speed: V, asphalt: 1, slide: .8, angle: .7 }, 4), scrape = await ride({ speed: V, glove: 1, contact: 0 }, 2), wind = await ride({ wind: .55, windHz: 860, buffet: .7, contact: 0 }, 6, [2, 3]);
  const cars = await Promise.all([0, 1, 2].map(kind => bake(ctx, K.movers(5), 2, [0, 0], MOVERS, { c0gain: 1, c0pan: 0, c0doppler: 1, c0dist: 4, c0speed: 14, c0kind: kind }, 3)));
  const other = await bake(ctx, K.movers(6), 2, [0, 0], MOVERS, { r0gain: 1, r0doppler: 1, r0dist: 3, r0speed: V }, 3), otherSlide = await bake(ctx, K.movers(7), 2, [0, 0], MOVERS, { r0gain: 1, r0doppler: 1, r0dist: 3, r0speed: V, r0slide: .8 }, 3);
  const land = await Promise.all(['sea', 'trees', 'field', 'night'].map(k => bake(ctx, K.place(4), 2, [0, 1], PLACE, { [k]: 1 }, 12)));

  const strip = (buffer: AudioBuffer | null, to: AudioNode, hz = 20000, placed = false) => {
    const src = ctx.createBufferSource(), air = ctx.createBiquadFilter(), gain = ctx.createGain(), pan = ctx.createStereoPanner();
    src.buffer = buffer; src.loop = true; air.type = 'lowpass'; air.frequency.value = hz; gain.gain.value = 0;
    src.connect(air).connect(gain); if (placed) gain.connect(pan).connect(to); else gain.connect(to);
    src.start(0, Math.random() * (buffer?.duration ?? 0)); sources.push(src);
    return { src, gain: fader(ctx, gain.gain, .04), rate: fader(ctx, src.playbackRate, .05), air: fader(ctx, calm(air.frequency), .06), pan: fader(ctx, pan.pan, .03) };
  };
  const roads = road.map(b => strip(b, desk.contact)), slide = strip(howl, desk.contact), puck = strip(scrape, desk.contact), gale = strip(wind, desk.wind), lands = land.map(b => strip(b, desk.place));
  const traffic = Array.from({ length: CAR_VOICES }, () => cars.map(b => strip(b, desk.movers, 20000, true)));
  const riders = Array.from({ length: RIDER_VOICES }, () => [strip(other, desk.movers, 20000, true), strip(otherSlide, desk.movers, 20000, true)]);
  const horns = traffic.map(() => { const g = ctx.createGain(), f = [415, 523].map(hz => { const o = ctx.createOscillator(); o.type = 'sawtooth'; o.frequency.value = hz; o.connect(g); o.start(); return o; }); g.gain.value = 0; g.connect(desk.movers); return { f, gain: fader(ctx, g.gain, .015) }; });
  return {
    ride(v) {
      const at = Math.max(v[1], 0), roll = at / V, bend = v[0] * Math.min(2, .45 + .55 * roll) * (1 + .3 * v[17]), loud = Math.pow(roll, .85) * v[7] * (1 - .2 * v[17]);
      roads.forEach((s, i) => { s.gain(v[2 + i] * loud); s.rate(bend); });
      slide.gain(Math.pow(v[8], 1.3) * Math.min(1.3, roll)); slide.rate(v[0] * (.72 + .28 * Math.min(1.8, roll)) * (.9 + .15 * Math.sin(Math.min(1.5, Math.abs(v[9]))))); slide.air(1500 + 14000 * v[8]);
      puck.gain(v[11] * Math.min(1, roll)); puck.rate(v[0] * (.7 + .3 * roll));
      gale.gain(v[12] / .55); gale.rate(v[0] * Math.min(1.8, .4 + .6 * v[13] / 860)); gale.air(600 + v[13] * 6);
    },
    movers(v) {
      traffic.forEach((set, i) => { const o = 1 + i * C; set.forEach((s, k) => { s.gain(k === (v[o + 5] | 0) ? v[o] : 0); s.pan(v[o + 1] * .85); s.rate(v[0] * v[o + 2]); s.air(700 + 17000 * Math.exp(-v[o + 3] / 28)); }); horns[i].gain(v[o + 6] * v[o] * .1); });
      riders.forEach((set, i) => { const o = 1 + CAR_VOICES * C + i * R; set.forEach((s, k) => { s.gain(v[o] * Math.pow(v[o + 4] / V, .8) * (k ? v[o + 5] : 1)); s.pan(v[o + 1] * .85); s.rate(v[0] * v[o + 2] * (.5 + .5 * v[o + 4] / V)); s.air(700 + 17000 * Math.exp(-v[o + 3] / 28)); }); });
    },
    place(v) { lands.forEach((s, i) => { s.gain(Math.pow(v[2 + i], i ? 1 : 1.35)); s.rate(v[0]); }); },
    stop() { for (const s of sources) s.stop(); for (const h of horns) for (const o of h.f) o.stop(); },
  };
}
