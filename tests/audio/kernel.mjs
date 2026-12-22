/** Runs one DSP kernel straight from Node (no browser) and writes wav files: `render(kind, seconds, t => values)`, `wav(path, channels)`. */
import { writeFileSync } from 'node:fs';
import { kernels, RIDE, MOVERS, PLACE, CAR_VOICES, RIDER_VOICES } from '../../src/audio/dsp.ts';

export const SR = 48000;
export function wav(path, chans, sr = SR) {
  const n = chans[0].length, c = chans.length, data = Buffer.alloc(44 + n * c * 4);
  data.write('RIFF', 0); data.writeUInt32LE(36 + n * c * 4, 4); data.write('WAVEfmt ', 8); data.writeUInt32LE(16, 16);
  data.writeUInt16LE(3, 20); data.writeUInt16LE(c, 22); data.writeUInt32LE(sr, 24); data.writeUInt32LE(sr * c * 4, 28);
  data.writeUInt16LE(c * 4, 32); data.writeUInt16LE(32, 34); data.write('data', 36); data.writeUInt32LE(n * c * 4, 40);
  for (let i = 0, o = 44; i < n; i++) for (let k = 0; k < c; k++, o += 4) data.writeFloatLE(chans[k][i], o);
  writeFileSync(path, data);
}

const K = kernels(SR, CAR_VOICES, RIDER_VOICES), H = kernels(SR / 2, CAR_VOICES, RIDER_VOICES, 0.5);
/** set(t) returns a record of parameter values at time t.  Cars, riders and the place run at half the rate, as in the game. */
export function render(name, names, channels, seconds, set, seed = 1, half = true) {
  const voice = (half && name !== 'ride' ? H : K)[name](seed), N = 128, total = Math.ceil(seconds * SR / N) * N;
  const out = Array.from({ length: channels }, () => new Float32Array(total)), block = out.map(() => new Float32Array(N)), p = new Float32Array(names.length);
  const t0 = performance.now();
  for (let i = 0; i < total; i += N) {
    const v = set(i / SR); names.forEach((k, j) => { p[j] = v[k] ?? 0; });
    voice(block, N, p);
    block.forEach((b, c) => out[c].set(b, i));
  }
  const ms = performance.now() - t0;
  return { out, load: ms / (seconds * 10) };         // percent of one core
}
export { RIDE, MOVERS, PLACE };
