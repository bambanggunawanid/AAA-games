/** Voices of chapter two on a pretended audio context: what starts, what makes room, what stops.  And the shipped loops, decoded. */
import { describe, expect, it } from 'vitest';
import { execFileSync, spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import type { AudioFrame, Cue } from '../../src/audio/types.ts';
import type { Sheet } from '../../src/audio/engine.ts';
import type { Desk } from '../../src/audio/desk.ts';
import { MOST, VOICES, createCues } from '../../src/audio/cues.ts';
import { MOST as FEW, createThings, heal } from '../../src/audio/things.ts';
import { crowdLevel, gearMix, placeValues, rideValues } from '../../src/audio/mapping.ts';
import { CAR_VOICES, PLACE, RIDE, RIDER_VOICES, kernels } from '../../src/audio/dsp.ts';
import { blank } from './scenes.ts';

const dir = new URL('../../public/assets/audio/', import.meta.url).pathname, sheet: Sheet = JSON.parse(readFileSync(dir + 'audio.json', 'utf8')), fight = sheet.fight!, hums = sheet.hums!;

/** Just enough of the Web Audio API to count sources and to see where every level is heading. */
function pretend() {
  const ctx = { currentTime: 0, running: new Set<object>(), started: 0, levels: [] as { to: number }[] };
  const param = (v = 0) => { const p = { value: v, to: 0, setTargetAtTime(x: number) { p.to = x; }, setValueAtTime(x: number) { p.to = x; }, cancelScheduledValues() {} }; return p; };
  const node = (more: object) => ({ connect: (n: object) => n, disconnect() {}, ...more });
  const make = {
    createGain: () => { const g = param(1); ctx.levels.push(g); return node({ gain: g }); }, createStereoPanner: () => node({ pan: param() }), createBiquadFilter: () => node({ frequency: param(350), Q: param(1), type: '' }),
    createBufferSource: () => { const s = node({ playbackRate: param(1), buffer: null, loop: false, loopStart: 0, loopEnd: 0, onended: null, start() { ctx.running.add(s); ctx.started++; }, stop() { ctx.running.delete(s); } }); return s; },
  };
  const all = Object.assign(ctx, make), out = node({}), desk = { contact: out, movers: out, place: out, cues: out, ui: out } as unknown as Desk;
  const data = new Float32Array(90 * 1000).fill(0.1), tape = { late: 0, buffer: { sampleRate: 1000, length: data.length, getChannelData: () => data } as unknown as AudioBuffer };
  return { ctx: all, as: all as unknown as BaseAudioContext, desk, tape };
}
const dice = () => { let s = 11; return () => (s = (s * 16807) % 2147483647) / 2147483647; };
const frame = (more: Partial<AudioFrame> = {}): AudioFrame => ({ ...blank(), sea: 0, ...more });
const rider = (i: number, gear: 0 | 1 | 2 | 3, z: number) => ({ id: 'r' + i, x: 2, y: 0.5, z, vx: 0, vy: 0, vz: 20, slide: 0, speed: 20, gear });

describe('one-shots in a fight', () => {
  const start = () => { const p = pretend(), c = createCues(p.as, p.desk, [{ ...p.tape, takes: { ...sheet.cues.takes, ...fight.takes } }], dice()); c.update(frame(), 1); return { p, c }; };
  it('stay within their number when sixteen riders shoot at once, and still let the near ones through', () => {
    const { p, c } = start(), shots: Cue[] = ['plasma', 'rocket', 'explosion', 'zap', 'plasma_hit', 'hurt', 'shove', 'alien', 'board_blast', 'blocked', 'skill_dash', 'skill_leap', 'cone', 'bush', 'crash', 'skill_wind'];
    let top = 0;
    for (let round = 0; round < 40; round++) { p.ctx.currentTime += 0.02; for (let i = 0; i < 16; i++) c.play(shots[(i + round) % 16], { x: 3 * Math.sin(i), y: 1, z: 60 - ((i * 7 + round) % 60) }); top = Math.max(top, c.busy); }
    expect(top).toBeLessThanOrEqual(VOICES); expect(top).toBeGreaterThan(VOICES - 6); expect(p.ctx.running.size).toBeLessThanOrEqual(VOICES);
    p.ctx.currentTime += 1; expect(c.play('hurt')).toBe(true); expect(c.play('unlock')).toBe(true); expect(c.busy).toBeLessThanOrEqual(VOICES);      // the own body and the menu are always heard
  });
  it('never play one sound more than a few times over each other; louder ones replace quieter ones and not the reverse', () => {
    const { p, c } = start(); for (let i = 0; i < 12; i++) { p.ctx.currentTime += 0.2; c.play('explosion', { x: 0, y: 0, z: 200 - i * 4 }); }
    expect(p.ctx.running.size).toBe(4); p.ctx.currentTime += 0.2; expect(c.play('explosion', { x: 0, y: 0, z: 400 })).toBe(false); expect(c.play('explosion', { x: 0, y: 0, z: 8 })).toBe(true); expect(p.ctx.running.size).toBe(4); expect(MOST).toBeLessThan(VOICES);
  });
  it('spend no voice on what is out of hearing', () => { const { c } = start(); expect(c.play('shove', { x: 0, y: 0, z: 300 })).toBe(false); expect(c.busy).toBe(0); });
  it('have a way of playing for every take in the files', () => { for (const name of Object.keys(fight.takes)) { const { c } = start(); expect(c.play(name as Cue), name).toBe(true); } });
  it('call frogs and an owl at night and never a gull or a finch', () => {
    const heard = (night: number) => { const { p, c } = start(), names = new Set<string>(), all = { ...sheet.cues.takes, ...fight.takes }; const make = p.ctx.createBufferSource as unknown as () => { start(when?: number, at?: number): void };
      p.ctx.createBufferSource = (() => { const s = make(), was = s.start; s.start = (_, at = 0) => { was(); for (const [k, t] of Object.entries(all)) if (t.some(x => Math.abs(x[0] - at) < 1e-6)) names.add(k); }; return s; }) as unknown as typeof p.ctx.createBufferSource;
      for (let t = 0; t < 180; t += 0.1) { p.ctx.currentTime = t; c.update(frame({ dt: 0.1, night, sea: 0.5, trees: 0.6 }), 1); for (const s of p.ctx.running) (s as { onended: (() => void) | null }).onended?.(); p.ctx.running.clear(); } return names; };
    const dark = heard(1), day = heard(0); expect([...dark].sort()).toEqual(['frog', 'owl']); expect(day.has('gull')).toBe(true); expect(day.has('frog')).toBe(false);
  });
});

describe('things that sound all the time', () => {
  const start = () => { const p = pretend(); return { p, t: createThings(p.as, p.desk, p.tape, hums.takes, dice()) }; };
  it('cost nothing on an empty road by day', () => { const { p, t } = start(); for (let i = 0; i < 100; i++) t.update(frame({ speed: 20 }), 1); expect(p.ctx.started).toBe(0); });
  it('keep to the nearest few with everything around at once, and stop when all is gone', () => {
    const { p, t } = start(), f = frame({ speed: 20, night: 1, gear: 3, ufo: { x: 0, y: 60, z: 40 }, riders: Array.from({ length: 15 }, (_, i) => rider(i, i % 2 ? 3 : 2, i * 2)),
      crowds: Array.from({ length: 12 }, (_, i) => ({ x: 9, y: 0, z: i * 10, n: 40 })), drones: Array.from({ length: 9 }, (_, i) => ({ id: 'd' + i, x: 1, y: 3, z: i, vx: 0, vy: 0, vz: 20 })),
      planes: Array.from({ length: 4 }, (_, i) => ({ id: 'p' + i, x: 50, y: 90, z: i * 30, vx: 0, vy: 0, vz: 50 })), burners: Array.from({ length: 6 }, (_, i) => ({ id: 'b' + i, x: 40, y: 40, z: i * 20, on: 1 })) });
    for (let i = 0; i < 120; i++) t.update(f, 1);
    const most = 3 + FEW.hover + FEW.jet + 2 * FEW.crowds + FEW.drones + FEW.planes + FEW.burners; expect(t.busy).toBe(most); expect(p.ctx.running.size).toBe(most);
    for (let i = 0; i < 100; i++) t.update(frame(), 1); expect(t.busy).toBe(0); expect(p.ctx.running.size).toBe(0);
  });
  it('swell the crowd as a rider comes by and let it calm down behind him', () => {
    const { p, t } = start(), loud = (z: number) => { for (let i = 0; i < 240; i++) t.update(frame({ speed: 16, crowds: [{ x: 6, y: 1, z, n: 40 }] }), 1); return Math.max(...p.ctx.levels.map(l => l.to)); };
    const far = loud(110), near = loud(4), behind = loud(-110); expect(near).toBeGreaterThan(8 * far); expect(behind).toBeLessThan(near / 8);
  });
  it('know the gear', () => {
    const at = (more: Partial<AudioFrame>) => gearMix(frame({ speed: 20, ...more }), { hover: 0, hoverRate: 1, hoverAir: 0, jet: 0, jetRate: 1 });
    expect(at({})).toMatchObject({ hover: 0, jet: 0 }); expect(at({ gear: 3 }).hover).toBeGreaterThan(0.5); expect(at({ gear: 3, speed: 25 }).hoverRate).toBeGreaterThan(at({ gear: 3, speed: 5 }).hoverRate);
    expect(at({ gear: 2, jet: 1 }).jet).toBeGreaterThan(10 * at({ gear: 2 }).jet); expect(at({ gear: 3, crashed: true }).hover).toBe(0);
    const v = (gear: 0 | 1 | 3) => { const o = rideValues(frame({ speed: 20, slide: 0.8, gear }), 1, 0, new Float32Array(RIDE.length)); return Object.fromEntries(RIDE.map((k, i) => [k, o[i]])); };
    expect(v(3)).toMatchObject({ contact: 0, slide: 0 }); expect(v(1)).toMatchObject({ contact: 1, skate: 1 }); expect(v(0)).toMatchObject({ contact: 1, skate: 0 });
    expect(crowdLevel(80, 1)).toBeGreaterThan(2 * crowdLevel(12, 1)); expect(placeValues(frame({ night: 1 }), 1, new Float32Array(PLACE.length))[PLACE.indexOf('night')]).toBe(1);
  });
});

/** Level (dB) and mean pitch (from the zero crossings of the slope) of a kernel at fixed values. */
function hearKernel(kind: 'ride' | 'place', names: string[], values: Record<string, number>) {
  const K = kernels(48000, CAR_VOICES, RIDER_VOICES), voice = K[kind](3), o = Array.from({ length: kind === 'ride' ? 4 : 2 }, () => new Float32Array(128)), p = Float32Array.from(names, k => values[k] ?? (k === 'rate' ? 1 : 0)); let sum = 0, slope = 0, last = 0;
  for (let i = 0; i < 48000 * 3; i += 128) { voice(o, 128, p); for (const x of o[0]) { sum += x * x; slope += (x - last) ** 2; last = x; } }
  return { db: 10 * Math.log10(sum / 48000 / 3 + 1e-12), hz: Math.sqrt(slope / sum) * 48000 / 2 / Math.PI };
}
describe('kernels of chapter two', () => {
  it('make wheel shoes brighter and not louder than a board', () => {
    const v = { speed: 16, asphalt: 1, contact: 1, rough: 0.3 }, board = hearKernel('ride', RIDE, v), shoes = hearKernel('ride', RIDE, { ...v, skate: 1 });
    expect(shoes.hz).toBeGreaterThan(1.25 * board.hz); expect(shoes.db).toBeLessThan(board.db); expect(shoes.db).toBeGreaterThan(board.db - 9);
  });
  it('sing at night, and the sea is clearer', () => {
    expect(hearKernel('place', PLACE, { night: 1 }).hz).toBeGreaterThan(2500); const day = hearKernel('place', PLACE, { sea: 0.8 }), night = hearKernel('place', PLACE, { sea: 0.8, night: 1 }); expect(night.db).toBeGreaterThan(day.db + 1); expect(night.db).toBeLessThan(day.db + 5);
  });
});

describe('heal', () => { it('makes the end of a loop run into its start', () => { const x = Float32Array.from({ length: 400 }, (_, i) => Math.sin(i * 0.1) + (i > 250 ? 0.3 : 0)), before = x.slice(); heal(x, 50, 300, 20); expect(x[349]).toBeCloseTo(x[49], 6); expect(x.slice(0, 330)).toEqual(before.slice(0, 330)); }); });

const ffmpeg = spawnSync('ffmpeg', ['-version']).status === 0;
describe.runIf(ffmpeg)('the shipped files, decoded', () => {
  const decode = (name: string, sr: number) => { const b = execFileSync('ffmpeg', ['-v', 'error', '-i', dir + name, '-f', 'f32le', '-ac', '1', '-ar', String(sr), '-'], { maxBuffer: 1e8 }); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
  const rms = (x: Float32Array) => Math.sqrt(x.reduce((s, v) => s + v * v, 0) / x.length);
  for (const ext of ['.ogg', '.mp3']) {
    it('loops turn without a tick: ' + ext, () => {
      const sr = hums.rate, x = decode(hums.file + ext, sr), loud: number[] = [];
      for (const [name, [[a, l]]] of Object.entries(hums.takes)) {
        const from = Math.round(a * sr), n = Math.round(l * sr); heal(x, from, n, Math.round(0.012 * sr)); const y = x.slice(from, from + n); let usual = 0; for (let i = 1; i < n; i++) usual = Math.max(usual, Math.abs(y[i] - y[i - 1]));
        expect(Math.abs(y[0] - y[n - 1]), name).toBeLessThan(usual); if (name !== 'night') loud.push(20 * Math.log10(rms(y)));
        const end = rms(y.slice(-600)), begin = rms(y.slice(0, 600)); if (name !== 'claps') expect(Math.abs(20 * Math.log10(end / begin)), name).toBeLessThan(8);      // hands are silence and noise in turn
      }
      expect(Math.max(...loud) - Math.min(...loud)).toBeLessThan(9); expect(Math.min(...loud)).toBeGreaterThan(-30);
    }, 20000);
    it('cues never clip and are in line with the first chapter: ' + ext, () => {
      const sr = 24000, x = decode(fight.file + ext, sr), old = decode(sheet.cues.file + ext, sr);
      const top = (d: Float32Array, takes: [number, number][]) => Math.max(...takes.map(([a, l]) => { const k = sr / 10, y = d.slice(a * sr, (a + l) * sr); let best = 0; for (let i = 0; i < Math.max(1, y.length - k); i += k / 4) best = Math.max(best, rms(y.slice(i, i + k))); return 20 * Math.log10(best); }));
      let peak = 0; for (const v of x.subarray(0.3 * sr)) peak = Math.max(peak, Math.abs(v)); expect(peak).toBeLessThan(0.98);
      const crash = top(old, sheet.cues.takes.crash), quiet = top(old, sheet.cues.takes.dove); for (const [name, takes] of Object.entries(fight.takes)) { const v = top(x, takes); expect(v, name).toBeLessThan(crash + 4); expect(v, name).toBeGreaterThan(quiet - 8); }
      expect(top(x, fight.takes.explosion)).toBeGreaterThan(top(x, fight.takes.plasma) + 4);
    }, 20000);
  }
});
